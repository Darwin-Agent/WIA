#!/usr/bin/env python3
"""Sample simulation-SFT trajectories with the AWM agent loop and world model.

A teacher policy proposes actions, the world model predicts the resulting
observations, and the paired trajectory is written for student fine-tuning.
Every private endpoint, credential location and dataset path is a module level
global with a non-routable placeholder default; override it with the matching
environment variable or CLI flag before running.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

SCRIPT_DIR = Path(__file__).resolve().parent
SIM_RL_ROOT = SCRIPT_DIR.parent / "sim_rl"
sys.path.insert(0, str(SIM_RL_ROOT))

from awm_rl.agent import AWMWorldModelSimulator, _normalize_tool_calls, parse_tool_calls
from awm_rl.prompts import agent_system_prompt
from awm_rl.tool_catalog import resolve_tool_schemas

# Training tasks: the AWM subset whose per-task tool domain has fewer than 30
# tools (the 2,310-task subset used by the paper).
DEFAULT_TASK_FILE = Path(
    os.environ.get("SIM_SFT_TASK_FILE", str(SIM_RL_ROOT / "prepared_awm" / "train_tools_lt30.jsonl"))
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs" / "trajectories"

# Teacher policy service (OpenAI-compatible).
DEFAULT_API_BASE_URL = os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")
DEFAULT_API_MODEL = os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")
DEFAULT_FALLBACK_API_MODEL = os.environ.get("POLICY_FALLBACK_MODEL", "Qwen3.8-max")
DEFAULT_API_KEY = os.environ.get("POLICY_API_KEY", "")
DEFAULT_KEY_FILE = Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))
DEFAULT_KEY_INDEX = int(os.environ.get("POLICY_API_KEY_INDEX", "1"))

# World model service (OpenAI-compatible, comma-separated base URL list).
DEFAULT_WORLD_MODEL_URLS = os.environ.get(
    "WORLD_MODEL_BASE_URLS", "http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1"
)
DEFAULT_WORLD_MODEL = os.environ.get("WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")
DEFAULT_WORLD_MODEL_API_KEY = os.environ.get("WORLD_MODEL_API_KEY", "EMPTY")

DEFAULT_MAX_TURNS = 50
DEFAULT_MAX_SEQ_LEN = 40960
DEFAULT_MAX_PROMPT_TOKENS = 16384
DEFAULT_CONTEXT_BUDGET_MARGIN = 2048
DEFAULT_MAX_TOOL_RESULT_TOKENS = 8000
DEFAULT_MAX_TOKENS = 8192

IM_END = "<|im_end|>"
IM_END_TOKEN_ID = 248046


class SamplerError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip()) or "item"


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False).strip()


def debug_print(message: str) -> None:
    if os.environ.get("AWM_SFT_DEBUG") == "1":
        print(f"[debug] {utc_now()} {message}", flush=True)


def read_api_key(path: Path, key_index: int) -> str:
    if DEFAULT_API_KEY:
        return DEFAULT_API_KEY
    if not path.exists():
        raise FileNotFoundError(f"API key file not found: {path}")
    keys = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not keys:
        raise ValueError(f"API key file contains no keys: {path}")
    if not 1 <= key_index <= len(keys):
        raise SystemExit(f"--api-key-index {key_index} is outside 1..{len(keys)}")
    return keys[key_index - 1]


def load_tasks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"task file not found: {path}")
    tasks: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SamplerError(f"invalid JSONL line: {exc}") from exc
        if isinstance(record, dict) and ("prompt" in record or "metadata" in record):
            tasks.append(record)
    return tasks


def task_id_of(task: dict[str, Any]) -> str:
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    scenario = str(metadata.get("scenario") or "").strip()
    task_id = metadata.get("task_id")
    if task_id is None:
        task_id = metadata.get("data_id")
    if task_id is None:
        task_id = metadata.get("id")
    if task_id is None:
        task_id = task.get("task_id")
    if task_id is None:
        task_id = task.get("data_id")
    if task_id is None:
        task_id = task.get("id")
    if task_id is None:
        return ""
    value = str(task_id).strip()
    return f"{scenario}_{value}" if scenario else value


def task_question(task: dict[str, Any]) -> str:
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    value = metadata.get("task") or task.get("task") or task.get("question") or ""
    if value:
        return _as_text(value)
    prompt = task.get("prompt")
    if isinstance(prompt, list):
        for message in prompt:
            if isinstance(message, dict) and message.get("role") == "user":
                return _as_text(message.get("content"))
    return ""


def task_ground_truth(task: dict[str, Any]) -> str:
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return _as_text(metadata.get("ground_truth") or task.get("ground_truth") or task.get("label") or "")


def task_messages(task: dict[str, Any]) -> list[dict[str, Any]]:
    prompt = task.get("prompt")
    if isinstance(prompt, list):
        messages: list[dict[str, Any]] = []
        for message in prompt:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "").strip()
            if role not in {"system", "user", "assistant", "tool"}:
                continue
            messages.append({"role": role, "content": message.get("content", "")})
        if any(m.get("role") == "system" for m in messages) and any(m.get("role") == "user" for m in messages):
            return messages
    question = task_question(task)
    tools = resolve_tool_schemas(task.get("metadata") if isinstance(task.get("metadata"), dict) else {})
    return [
        {"role": "system", "content": agent_system_prompt(tools)},
        {"role": "user", "content": question},
    ]


def _explicit_think_content(reasoning_content: str, content: str) -> str:
    text = (content or "").strip()
    reasoning = (reasoning_content or "").strip()
    if not reasoning:
        return text
    if "<think>" in text or "</think>" in text:
        return text
    return f"<think>{reasoning}</think>\n{text}" if text else f"<think>{reasoning}</think>"

def _estimate_text_tokens(text: Any) -> int:
    if not text:
        return 0
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    return max(1, len(text.encode("utf-8")) // 3)


def _estimate_message_tokens(message: dict[str, Any]) -> int:
    tokens = _estimate_text_tokens(message.get("content", ""))
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        tokens += _estimate_text_tokens(tool_calls)
    tokens += _estimate_text_tokens(message.get("role", ""))
    return tokens + 2


def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(_estimate_message_tokens(message) for message in messages)


def _split_message_blocks(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    prefix: list[dict[str, Any]] = []
    for message in messages:
        prefix.append(message)
        if message.get("role") == "user":
            break
    if not prefix:
        return [], [list(messages)]

    blocks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for message in messages[len(prefix):]:
        if message.get("role") == "assistant" and current:
            blocks.append(current)
            current = [message]
        else:
            current.append(message)
    if current:
        blocks.append(current)
    return prefix, blocks


def _truncate_tool_output(text: str, max_tokens: int) -> str:
    text = _as_text(text)
    if max_tokens <= 0 or _estimate_text_tokens(text) <= max_tokens:
        return text
    chars_per_token = max(1, len(text) // max(1, _estimate_text_tokens(text)))
    limit = max(1, int(max_tokens * chars_per_token * 0.9))
    return text[:limit] + "\n...[truncated]..."


def _prepare_messages_with_prompt_cap(
    messages: list[dict[str, Any]],
    max_seq_len: int,
    max_prompt_tokens: int,
    context_budget_margin: int,
    requested_max_tokens: int,
) -> tuple[list[dict[str, Any]], int]:
    prompt_tokens = _estimate_messages_tokens(messages)
    completion_budget = max_seq_len - prompt_tokens - context_budget_margin
    completion_budget = max(1, min(requested_max_tokens, completion_budget))
    if prompt_tokens <= max_prompt_tokens:
        return messages, completion_budget

    prefix, blocks = _split_message_blocks(messages)
    candidate_blocks = list(blocks)
    while candidate_blocks:
        candidate: list[dict[str, Any]] = list(prefix)
        for block in candidate_blocks:
            candidate.extend(block)
        candidate_tokens = _estimate_messages_tokens(candidate)
        if candidate_tokens <= max_prompt_tokens:
            completion_budget = max_seq_len - candidate_tokens - context_budget_margin
            return candidate, max(1, min(requested_max_tokens, completion_budget))
        candidate_blocks = candidate_blocks[1:]

    fallback = list(prefix)
    fallback_tokens = _estimate_messages_tokens(fallback)
    completion_budget = max_seq_len - fallback_tokens - context_budget_margin
    return fallback, max(1, min(requested_max_tokens, completion_budget))


def _decode_tool_arguments(function: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    raw_arguments = function.get("arguments", "{}")
    if isinstance(raw_arguments, dict):
        return raw_arguments, None
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except Exception as exc:
            return {}, f"invalid JSON arguments: {type(exc).__name__}: {exc}"
        if not isinstance(arguments, dict):
            return {}, "tool arguments must be a JSON object"
        return arguments, None
    return {}, "tool arguments must be a JSON string or object"


class AgentClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        fallback_model: str,
        fallback_base_url: str,
        force_fallback: bool,
        temperature: float,
        top_p: float,
        timeout: float,
        retries: int,
        enable_thinking: bool,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.fallback_model = fallback_model
        self.fallback_base_url = (fallback_base_url or base_url).rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.retries = retries
        self.enable_thinking = enable_thinking
        self.force_fallback = force_fallback

        self.primary_http = httpx.AsyncClient(timeout=timeout, trust_env=False)
        self.primary_client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=api_key,
            default_headers={"api-key": api_key},
            max_retries=0,
            http_client=self.primary_http,
        )
        self.fallback_http = None
        self.fallback_client = None
        if fallback_model and fallback_model != model:
            self.fallback_http = httpx.AsyncClient(timeout=timeout, trust_env=False)
            self.fallback_client = AsyncOpenAI(
                base_url=self.fallback_base_url,
                api_key=api_key,
                default_headers={"api-key": api_key},
                max_retries=0,
                http_client=self.fallback_http,
            )

    def base_url_for_model(self, model: str) -> str:
        if model == self.fallback_model and self.fallback_client is not None:
            return self.fallback_base_url
        return self.base_url

    async def _request(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str,
        max_tokens: int,
    ) -> Any:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools or None,
            "tool_choice": tool_choice,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stop": [IM_END],
            "extra_body": {
                "stop_token_ids": [IM_END_TOKEN_ID],
                "enable_thinking": self.enable_thinking,
            },
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        response = await client.chat.completions.create(**payload)
        if not getattr(response, "choices", None):
            raise SamplerError("agent returned no choices")
        return response

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        tool_choice: str,
        max_tokens: int,
    ) -> tuple[Any, str]:
        candidates: list[tuple[str, AsyncOpenAI]] = []
        if self.force_fallback and self.fallback_client is not None:
            candidates.append((self.fallback_model, self.fallback_client))
        else:
            candidates.append((self.model, self.primary_client))
            if self.fallback_client is not None:
                candidates.append((self.fallback_model, self.fallback_client))

        errors: list[str] = []
        for model, client in candidates:
            for attempt in range(self.retries + 1):
                try:
                    response = await self._request(
                        client=client,
                        model=model,
                        messages=messages,
                        tools=tools,
                        tool_choice=tool_choice,
                        max_tokens=max_tokens,
                    )
                    return response, model
                except Exception as exc:
                    errors.append(f"{model}: {type(exc).__name__}: {exc}")
                    if attempt < self.retries:
                        await asyncio.sleep(min(2 ** attempt, 8))
        raise SamplerError("agent request failed after retries: " + " | ".join(errors[-3:]))

    async def aclose(self) -> None:
        await self.primary_client.close()
        if self.fallback_client is not None:
            await self.fallback_client.close()


def configure_world_model_env(args: argparse.Namespace) -> None:
    os.environ["AGENTIC_RL_USE_WORLD_MODEL"] = "1"
    os.environ["AGENTIC_RL_WORLD_MODEL_BASE_URL"] = args.world_model_urls
    os.environ["AGENTIC_RL_WORLD_MODEL_MODEL"] = args.world_model
    os.environ["AGENTIC_RL_WORLD_MODEL_API_KEY"] = args.world_model_api_key
    os.environ["AGENTIC_RL_WORLD_MODEL_MAX_TOKENS"] = str(args.world_max_tokens)
    os.environ["AGENTIC_RL_WORLD_MODEL_TEMPERATURE"] = str(args.world_temperature)
    os.environ["AGENTIC_RL_WORLD_MODEL_TOP_P"] = str(args.world_top_p)


def _assistant_message(content: str, tool_calls: list[dict[str, Any]]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


async def run_rollout(
    task: dict[str, Any],
    attempt: int,
    *,
    args: argparse.Namespace,
    agent: AgentClient,
    world_model: AWMWorldModelSimulator,
) -> dict[str, Any]:
    task_id = task_id_of(task)
    question = task_question(task)
    if not task_id:
        raise SamplerError("task has no task_id")
    if not question:
        raise SamplerError(f"task {task_id} has no question")

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    tool_schemas = resolve_tool_schemas(metadata)
    valid_tool_names = {str(tool.get("function", {}).get("name") or "") for tool in tool_schemas if tool.get("function")}

    started_at = utc_now()
    prompt_messages = task_messages(task)
    messages: list[dict[str, Any]] = prompt_messages or [
        {"role": "system", "content": agent_system_prompt(tool_schemas)},
        {"role": "user", "content": question},
    ]

    turns = 0
    total_tool_calls = 0
    last_content = ""
    final_turn = False
    used_tokens = _estimate_messages_tokens(messages)
    invalid_tool_calls: list[dict[str, Any]] = []
    turn_tool_call_counts: list[int] = []
    turn_records: list[dict[str, Any]] = []
    world_model_calls: list[dict[str, Any]] = []
    model_used = agent.model
    status = "completed"
    termination_reason = "final_answer"
    error: str | None = None

    try:
        debug_print(f"rollout_start task_id={task_id} attempt={attempt} max_turns={args.max_turns}")
        while turns < args.max_turns or final_turn:
            turns += 1
            messages, completion_budget = _prepare_messages_with_prompt_cap(
                messages,
                args.max_seq_len,
                args.max_prompt_tokens,
                args.context_budget_margin,
                args.max_tokens,
            )
            tool_choice = "none" if (final_turn or not tool_schemas) else "auto"
            debug_print(
                f"agent_request task_id={task_id} attempt={attempt} turn={turns} "
                f"messages={len(messages)} max_tokens={completion_budget} tool_choice={tool_choice}"
            )
            response, model_used = await agent.complete(
                messages,
                tools=tool_schemas,
                tool_choice=tool_choice,
                max_tokens=completion_budget,
            )
            choice = response.choices[0]
            assistant = choice.message
            content = _as_text(assistant.content)
            reasoning_content = _as_text(getattr(assistant, "reasoning_content", None))
            finish_reason = str(getattr(choice, "finish_reason", "") or "")

            cleaned_content, parsed_calls = parse_tool_calls(content, total_tool_calls)
            native_calls = _normalize_tool_calls(getattr(assistant, "tool_calls", None) or [])
            if native_calls and not any((call.get("function") or {}).get("name") for call in native_calls):
                native_calls = []
            tool_calls = native_calls or parsed_calls
            tool_call_source = "native" if native_calls else ("qwen3_coder_text" if parsed_calls else "none")
            turn_tool_call_counts.append(len(tool_calls))
            if len(tool_calls) > 1:
                tool_calls = tool_calls[:1]

            assistant_text = _explicit_think_content(reasoning_content, cleaned_content)
            messages.append(_assistant_message(assistant_text, tool_calls))
            used_tokens = _estimate_messages_tokens(messages)

            turn_record: dict[str, Any] = {
                "turn": turns,
                "assistant_content": assistant_text,
                "assistant_content_raw": content,
                "assistant_cleaned_content": cleaned_content,
                "reasoning_content": reasoning_content,
                "think_content": f"<think>{reasoning_content}</think>" if reasoning_content else "",
                "finish_reason": finish_reason,
                "tool_call_source": tool_call_source,
                "parsed_tool_calls": tool_calls,
                "tool_call_count_before_limit": turn_tool_call_counts[-1],
                "executed_tool_calls": [],
                "tool_responses": [],
                "used_tokens": used_tokens,
                "final_answer_turn": final_turn,
            }

            if not tool_calls:
                final_assistant_text = _explicit_think_content(reasoning_content, content)
                last_content = final_assistant_text
                messages[-1]["content"] = final_assistant_text
                turn_record["assistant_content"] = final_assistant_text
                turn_record["final_answer"] = final_assistant_text
                turn_records.append(turn_record)
                termination_reason = "turn_budget_final_answer" if final_turn else "final_answer"
                break

            if final_turn:
                last_content = assistant_text
                turn_record["final_answer"] = assistant_text
                turn_records.append(turn_record)
                termination_reason = "turn_budget_final_answer"
                break

            simulation_messages = list(messages)
            tool_responses: list[tuple[str, str, str]] = []
            for index, tool_call in enumerate(tool_calls):
                function = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
                if not isinstance(function, dict):
                    function = {"name": "", "arguments": {}}
                tool_name = str(function.get("name") or "")
                tool_call_id = str(tool_call.get("id") or f"call_{turns}_{index}")
                call_record: dict[str, Any] = {"message": "", "base_url": ""}
                arguments, argument_error = _decode_tool_arguments(function)

                if tool_name not in valid_tool_names:
                    observation = json.dumps(
                        {"error": f"unknown tool in current tool domain: {tool_name}"},
                        ensure_ascii=False,
                    )
                    invalid_tool_calls.append({"turn": turns, "call_index": index, "name": tool_name})
                    call_record = {"message": observation, "base_url": ""}
                else:
                    simulation_call = json.loads(json.dumps(tool_call))
                    simulation_call.setdefault("function", {})["arguments"] = json.dumps(arguments, ensure_ascii=False)
                    try:
                        observation, call_record = await world_model.simulate_tool_calls(
                            simulation_messages,
                            [simulation_call],
                            tool_schemas,
                        )
                    except Exception as exc:
                        observation = json.dumps(
                            {"error": f"world model simulation failed: {type(exc).__name__}: {exc}"},
                            ensure_ascii=False,
                        )
                        call_record = {
                            "message": observation,
                            "base_url": "",
                            "simulation_error": str(exc),
                        }
                    call_record.update({"turn": turns, "call_index": index})
                    world_model_calls.append(call_record)

                if argument_error is not None:
                    call_record["argument_error"] = argument_error
                call_record["message"] = observation
                total_tool_calls += 1
                tool_responses.append((tool_call_id, tool_name, observation))
                turn_record["executed_tool_calls"].append(
                    {
                        "index": index,
                        "id": tool_call_id,
                        "name": tool_name,
                        "arguments": arguments,
                        "observation": observation,
                        "tool_call_record": call_record,
                    }
                )
                turn_record["tool_responses"].append(observation)

            for tool_call_id, tool_name, observation in tool_responses:
                truncated_observation = _truncate_tool_output(observation, args.max_tool_result_tokens)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "name": tool_name,
                        "content": truncated_observation,
                    }
                )
            used_tokens = _estimate_messages_tokens(messages)
            turn_records.append(turn_record)

            if turns >= args.max_turns:
                final_turn = True
                termination_reason = "turn_budget_final_answer"

    except Exception as exc:
        status = "failed"
        termination_reason = "error"
        error = f"{type(exc).__name__}: {exc}"
        debug_print(f"rollout_error task_id={task_id} attempt={attempt} error={error}")

    agent_metrics = {
        "turns": turns,
        "tool_calls": total_tool_calls,
        "turn_budget_exhausted": final_turn,
        "max_seq_len": args.max_seq_len,
        "max_prompt_tokens": args.max_prompt_tokens,
        "context_budget_margin": args.context_budget_margin,
        "used_tokens": used_tokens,
        "remaining_tokens": max(0, args.max_seq_len - used_tokens),
        "invalid_tool_calls": len(invalid_tool_calls),
        "turn_tool_call_counts": turn_tool_call_counts,
    }

    record = {
        "record_type": "trajectory",
        "task_id": task_id,
        "attempt": attempt,
        "question": question,
        "ground_truth": task_ground_truth(task),
        "scenario": metadata.get("scenario"),
        "domain": metadata.get("domain"),
        "tool_domain": metadata.get("tool_domain") or metadata.get("tool_names"),
        "status": status,
        "termination_reason": termination_reason,
        "turns": turns,
        "total_tool_calls": total_tool_calls,
        "final_answer": last_content,
        "error": error,
        "messages": messages,
        "turn_records": turn_records,
        "agent_metrics": agent_metrics,
        "world_model_calls": world_model_calls,
        "invalid_tool_calls": invalid_tool_calls,
        "turn_tool_call_counts": turn_tool_call_counts,
        "agent_model": model_used,
        "agent_base_url": agent.base_url_for_model(model_used),
        "fallback_model": agent.fallback_model,
        "world_model": args.world_model,
        "world_model_urls": parse_world_model_urls(args.world_model_urls),
        "started_at": started_at,
        "finished_at": utc_now(),
    }
    debug_print(
        f"rollout_end task_id={task_id} attempt={attempt} status={status} "
        f"termination_reason={termination_reason} turns={turns} final_len={len(last_content or '')}"
    )
    return record


async def write_record_locked(
    lock: asyncio.Lock,
    output_dir: Path,
    record: dict[str, Any],
    *,
    manifest_path: Path,
    combined_path: Path,
) -> None:
    task_slug = safe_name(str(record["task_id"]))
    attempt = int(record["attempt"])
    attempt_slug = f"attempt-{attempt:03d}"
    trajectory_path = output_dir / "trajectories" / task_slug / f"{attempt_slug}.json"
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    async with lock:
        trajectory_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with manifest_path.open("a", encoding="utf-8") as manifest:
            manifest.write(
                json.dumps(
                    {
                        "task_id": record["task_id"],
                        "attempt": attempt,
                        "status": record["status"],
                        "termination_reason": record["termination_reason"],
                        "turns": record["turns"],
                        "total_tool_calls": record["total_tool_calls"],
                        "output_file": str(trajectory_path),
                        "error": record["error"],
                        "finished_at": record["finished_at"],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
        with combined_path.open("a", encoding="utf-8") as combined:
            combined.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_completed(manifest_path: Path) -> set[tuple[str, int]]:
    completed: set[tuple[str, int]] = set()
    if not manifest_path.exists():
        return completed
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") == "completed":
            try:
                completed.add((str(record["task_id"]), int(record["attempt"])))
            except (KeyError, TypeError, ValueError):
                pass
    return completed


def parse_world_model_urls(raw: str) -> list[str]:
    urls: list[str] = []
    for item in re.split(r"[\s,]+", raw or ""):
        item = item.strip().rstrip("/")
        if not item:
            continue
        if not item.endswith("/v1"):
            item += "/v1"
        if item not in urls:
            urls.append(item)
    return urls


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", type=Path, default=DEFAULT_TASK_FILE)
    parser.add_argument("--task-id", action="append", default=[], help="repeatable task_id filter")
    parser.add_argument("--limit", type=int, default=0, help="max tasks; 0 means all")
    parser.add_argument(
        "--rounds",
        "--attempts",
        dest="rounds",
        type=int,
        default=3,
        help="trajectory attempts per task",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument("--api-base-url", default=DEFAULT_API_BASE_URL)
    parser.add_argument("--api-key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--api-key-index", type=int, default=DEFAULT_KEY_INDEX)
    parser.add_argument("--model", default=DEFAULT_API_MODEL)
    parser.add_argument("--fallback-model", default=DEFAULT_FALLBACK_API_MODEL)
    parser.add_argument("--fallback-base-url", default="")
    parser.add_argument("--force-fallback", action="store_true")
    parser.add_argument("--agent-temperature", type=float, default=1.0)
    parser.add_argument("--agent-top-p", type=float, default=0.95)
    parser.add_argument("--enable-thinking", action="store_true", default=True)
    parser.add_argument("--no-enable-thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--agent-retries", type=int, default=3)

    parser.add_argument(
        "--world-model-urls",
        default=DEFAULT_WORLD_MODEL_URLS,
    )
    parser.add_argument("--world-model", default=DEFAULT_WORLD_MODEL)
    parser.add_argument(
        "--world-model-api-key",
        default=DEFAULT_WORLD_MODEL_API_KEY,
    )
    parser.add_argument("--world-temperature", type=float, default=0.6)
    parser.add_argument("--world-top-p", type=float, default=0.95)
    parser.add_argument("--world-max-tokens", type=int, default=4096)

    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS)
    parser.add_argument("--context-budget-margin", type=int, default=DEFAULT_CONTEXT_BUDGET_MARGIN)
    parser.add_argument("--max-tool-result-tokens", type=int, default=DEFAULT_MAX_TOOL_RESULT_TOKENS)

    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.agent_retries < 0:
        parser.error("--agent-retries must be non-negative")
    if args.api_key_index < 1:
        parser.error("--api-key-index is 1-based and must be positive")
    if args.max_seq_len < 1:
        parser.error("--max-seq-len must be positive")
    if args.max_prompt_tokens < 1:
        parser.error("--max-prompt-tokens must be positive")
    if args.max_prompt_tokens + args.max_tokens >= args.max_seq_len:
        parser.error("--max-prompt-tokens + --max-tokens must be smaller than --max-seq-len")
    if args.context_budget_margin < 1:
        parser.error("--context-budget-margin must be positive")
    return args


def disable_proxy_env() -> None:
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"


async def async_main(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.task_file)
    if args.task_id:
        wanted = set(args.task_id)
        tasks = [task for task in tasks if task_id_of(task) in wanted]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    jobs = [
        (task, attempt)
        for attempt in range(1, args.rounds + 1)
        for task in tasks
    ]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    combined_path = output_dir / "trajectories.jsonl"

    world_model_urls = parse_world_model_urls(args.world_model_urls)
    if not world_model_urls:
        raise SystemExit("at least one world-model URL is required")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "task_file": str(args.task_file),
                    "tasks": len(tasks),
                    "rounds_per_task": args.rounds,
                    "jobs": len(jobs),
                    "concurrency": args.concurrency,
                    "model": args.model,
                    "fallback_model": args.fallback_model,
                    "force_fallback": args.force_fallback,
                    "api_base_url": args.api_base_url,
                    "api_key_index": args.api_key_index,
                    "world_model_urls": world_model_urls,
                    "world_model": args.world_model,
                    "max_turns": args.max_turns,
                    "max_seq_len": args.max_seq_len,
                    "max_prompt_tokens": args.max_prompt_tokens,
                    "max_response_tokens": args.max_tokens,
                    "agent_temperature": args.agent_temperature,
                    "agent_top_p": args.agent_top_p,
                    "enable_thinking": args.enable_thinking,
                    "output_dir": str(output_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    api_key = read_api_key(args.api_key_file, args.api_key_index)
    completed = load_completed(manifest_path) if args.resume else set()
    pending_jobs = [
        (task, attempt)
        for task, attempt in jobs
        if (task_id_of(task), attempt) not in completed
    ]

    agent = AgentClient(
        base_url=args.api_base_url,
        api_key=api_key,
        model=args.model,
        fallback_model=args.fallback_model,
        fallback_base_url=args.fallback_base_url or args.api_base_url,
        force_fallback=args.force_fallback,
        temperature=args.agent_temperature,
        top_p=args.agent_top_p,
        timeout=args.request_timeout,
        retries=args.agent_retries,
        enable_thinking=args.enable_thinking,
    )
    configure_world_model_env(args)
    try:
        world_model = AWMWorldModelSimulator()
    except Exception as exc:
        await agent.aclose()
        raise SystemExit(f"failed to create world-model simulator: {exc}")

    lock = asyncio.Lock()
    semaphore = asyncio.Semaphore(args.concurrency)
    finished = 0
    failures = 0

    async def guarded(task: dict[str, Any], attempt: int) -> None:
        nonlocal finished, failures
        async with semaphore:
            try:
                record = await run_rollout(
                    task,
                    attempt,
                    args=args,
                    agent=agent,
                    world_model=world_model,
                )
            except Exception as exc:
                record = {
                    "record_type": "trajectory",
                    "task_id": task_id_of(task),
                    "attempt": attempt,
                    "question": task_question(task),
                    "ground_truth": task_ground_truth(task),
                    "status": "failed",
                    "termination_reason": "error",
                    "turns": 0,
                    "total_tool_calls": 0,
                    "final_answer": "",
                    "error": f"{type(exc).__name__}: {exc}",
                    "messages": [],
                    "turn_records": [],
                    "agent_metrics": {},
                    "world_model_calls": [],
                    "invalid_tool_calls": [],
                    "turn_tool_call_counts": [],
                    "agent_model": agent.model,
                    "agent_base_url": agent.base_url,
                    "fallback_model": agent.fallback_model,
                    "world_model": args.world_model,
                    "world_model_urls": world_model_urls,
                    "started_at": utc_now(),
                    "finished_at": utc_now(),
                }
            await write_record_locked(
                lock,
                output_dir,
                record,
                manifest_path=manifest_path,
                combined_path=combined_path,
            )
            finished += 1
            if record["status"] != "completed":
                failures += 1
            if finished % 10 == 0 or finished == len(pending_jobs):
                print(
                    json.dumps(
                        {
                            "finished": finished,
                            "pending": len(pending_jobs),
                            "failures": failures,
                            "task_id": record["task_id"],
                            "attempt": record["attempt"],
                            "status": record["status"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    print(
        json.dumps(
            {
                "tasks": len(tasks),
                "jobs": len(jobs),
                "pending_jobs": len(pending_jobs),
                "concurrency": args.concurrency,
                "model": args.model,
                "fallback_model": args.fallback_model,
                "force_fallback": args.force_fallback,
                "api_base_url": args.api_base_url,
                "api_key_index": args.api_key_index,
                "world_model_urls": world_model_urls,
                "world_model": args.world_model,
                "max_turns": args.max_turns,
                "max_seq_len": args.max_seq_len,
                "max_prompt_tokens": args.max_prompt_tokens,
                "max_response_tokens": args.max_tokens,
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    if not pending_jobs:
        print(json.dumps({"finished": 0, "failures": 0}, ensure_ascii=False), flush=True)
        await agent.aclose()
        await world_model.aclose()
        return 0

    try:
        await asyncio.gather(
            *(asyncio.create_task(guarded(task, attempt)) for task, attempt in pending_jobs)
        )
    finally:
        await agent.aclose()
        await world_model.aclose()

    print(json.dumps({"finished": finished, "failures": failures}, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    args = parse_args()
    disable_proxy_env()
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
