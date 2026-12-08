"""Multi-turn AWM agent loop with dynamic environment tool domains."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any

import httpx
from openai import AsyncOpenAI

from awm_rl.prompts import (
    ACTION_MARKER,
    OBSERVATION_MARKER,
    GOAL_MARKER,
    agent_system_prompt,
    action_block,
    format_world_user_prompt,
    strip_marker,
    world_system_prompt,
)
from awm_rl.tool_catalog import resolve_tool_schemas

DEFAULT_MAX_TURNS = int(os.environ.get("AGENTIC_RL_MAX_TURNS", "20"))
DEFAULT_MAX_TOOL_CALLS_PER_TURN = int(os.environ.get("AGENTIC_RL_MAX_TOOL_CALLS_PER_TURN", "1"))
DEFAULT_TIMEOUT = float(os.environ.get("AGENTIC_RL_AGENT_TIMEOUT", "180"))

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
_QWEN3_FUNCTION_RE = re.compile(r"<function=([^>]+)>(.*?)</function>", re.IGNORECASE | re.DOTALL)
_QWEN3_PARAMETER_RE = re.compile(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.IGNORECASE | re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_IM_END = "<|im_end|>"
_IM_END_TOKEN_ID = 248046
_SGLANG_EXTRA_BODY_KEYS = {
    "top_k",
    "min_tokens",
    "stop_token_ids",
    "skip_special_tokens",
    "no_stop_trim",
    "spaces_between_special_tokens",
}


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _strip_thinking(text: str) -> str:
    return _THINK_TAG_RE.sub("", text or "").strip()


def _normalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for call in tool_calls or []:
        if isinstance(call, dict):
            out.append(call)
            continue
        if hasattr(call, "model_dump"):
            out.append(call.model_dump())
            continue
    return out


def _parse_json(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        match = _JSON_OBJECT_RE.search(text)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass
    return None


def parse_tool_calls(content: str, next_id: int = 0) -> tuple[str, list[dict[str, Any]]]:
    cleaned = content or ""
    calls: list[dict[str, Any]] = []
    for index, match in enumerate(_TOOL_CALL_RE.finditer(cleaned)):
        block = match.group(1).strip()
        obj = _parse_json(block)
        if isinstance(obj, dict):
            function = obj.get("function")
            if isinstance(function, dict):
                name = str(function.get("name") or obj.get("name") or "")
                args = function.get("arguments") or obj.get("arguments") or obj.get("parameters") or {}
            else:
                name = str(obj.get("name") or function or "")
                args = obj.get("arguments") or obj.get("parameters") or {}
            if not name:
                continue
            calls.append(
                {
                    "id": f"call_{next_id + index}",
                    "type": "function",
                    "function": {"name": name, "arguments": _as_text(args) if not isinstance(args, str) else args},
                }
            )
        else:
            for function_match in _QWEN3_FUNCTION_RE.finditer(block):
                name = function_match.group(1).strip()
                if not name:
                    continue
                parameters: dict[str, Any] = {}
                for parameter_match in _QWEN3_PARAMETER_RE.finditer(function_match.group(2)):
                    parameter_name = parameter_match.group(1).strip()
                    if not parameter_name:
                        continue
                    raw_value = parameter_match.group(2).strip()
                    try:
                        parameter_value = json.loads(raw_value)
                    except Exception:
                        parameter_value = raw_value
                    parameters[parameter_name] = parameter_value
                calls.append(
                    {
                        "id": f"call_{next_id + len(calls)}",
                        "type": "function",
                        "function": {"name": name, "arguments": _as_text(parameters)},
                    }
                )
        cleaned = cleaned.replace(match.group(0), "", 1)
    return cleaned.strip(), calls


def _assistant_message(content: str, tool_calls: list[dict[str, Any]]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


class AWMWorldModelSimulator:
    def __init__(self):
        raw_urls = os.environ.get("AGENTIC_RL_WORLD_MODEL_BASE_URL", "").strip()
        if not raw_urls:
            raise ValueError("AGENTIC_RL_WORLD_MODEL_BASE_URL is required for world-model mode")
        self.base_urls = [u.rstrip("/") + "/v1" if not u.rstrip("/").endswith("/v1") else u.rstrip("/") for u in re.split(r"[\s,]+", raw_urls) if u]
        self.model = os.environ.get("AGENTIC_RL_WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")
        self.api_key = os.environ.get("AGENTIC_RL_WORLD_MODEL_API_KEY", "EMPTY")
        self.temperature = float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6"))
        self.top_p = float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95"))
        self.max_tokens = int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "4096"))
        self._clients = [
            AsyncOpenAI(base_url=url, api_key=self.api_key, timeout=300.0, http_client=httpx.AsyncClient(trust_env=False))
            for url in self.base_urls
        ]

    async def aclose(self) -> None:
        for client in self._clients:
            await client.close()

    def _messages_to_turns(self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> tuple[str, list[tuple[str, str]], list[str]]:
        question_index = -1
        for i, message in enumerate(messages):
            if message.get("role") == "user":
                question_index = i
                break
        prefix = f"{GOAL_MARKER}\n{_as_text(messages[question_index].get('content', ''))}" if question_index >= 0 else GOAL_MARKER
        completed: list[tuple[str, str]] = []
        pending_actions: list[str] = []
        pending_obs: list[str] = []
        for message in messages[question_index + 1 :]:
            role = message.get("role")
            if role == "assistant":
                calls = _normalize_tool_calls(message.get("tool_calls") or [])
                text_calls = parse_tool_calls(_as_text(message.get("content", "")))[1]
                if text_calls:
                    calls = text_calls
                if calls:
                    if pending_actions and pending_obs:
                        for action, obs in zip(pending_actions, pending_obs):
                            completed.append((action, obs))
                    pending_actions = [action_block([call], tool_schemas) for call in calls]
                    pending_obs = []
            elif role in {"tool", "user"}:
                content = _as_text(message.get("content", ""))
                if content.strip() and pending_actions:
                    pending_obs.append(f"{OBSERVATION_MARKER}\n{content.strip()}")
        if pending_actions and pending_obs:
            for action, obs in zip(pending_actions, pending_obs):
                completed.append((action, obs))
        pending = pending_actions[len(pending_obs) :] if len(pending_actions) > len(pending_obs) else []
        return prefix, completed, pending

    async def simulate_tool_calls(self, messages: list[dict[str, Any]], tool_calls: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        prefix, completed, _ = self._messages_to_turns(messages, tool_schemas)
        current = action_block(tool_calls, tool_schemas)
        system = world_system_prompt(tool_schemas, stable_key=str(len(completed)))
        prompt = format_world_user_prompt(prefix, completed, current)
        client = self._clients[int(time.time()) % len(self._clients)]
        response = await client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=[_IM_END],
            extra_body={"stop_token_ids": [_IM_END_TOKEN_ID]},
        )
        if response.choices:
            message = response.choices[0].message
            content = _as_text(message.content)
            reasoning = _as_text(getattr(message, "reasoning_content", None))
            if OBSERVATION_MARKER in content:
                raw = content
            elif OBSERVATION_MARKER in reasoning:
                raw = reasoning
            else:
                raw = content or reasoning
        else:
            raw = ""
        observation = strip_marker(raw or "", OBSERVATION_MARKER)
        record = {"message": observation, "base_url": str(client.base_url)}
        return observation, record


class AWMRealEnvironmentClient:
    """Optional real AWM environment client.

    The real path is intentionally small: it expects a running AWM MCP endpoint
    and calls the two meta-tools ``list_tools`` and ``call_tool`` through a
    minimal MCP JSON-RPC client.
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=120.0, trust_env=False)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def call(self, tool_name: str, arguments: dict[str, Any]) -> str:
        payload = {"jsonrpc": "2.0", "id": int(time.time() * 1000), "method": "tools/call", "params": {"name": tool_name, "arguments": arguments}}
        response = await self._client.post(self.base_url, json=payload)
        response.raise_for_status()
        return response.text


async def run_agent(base_url: str, prompt: Any, request_kwargs: dict[str, Any], metadata: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    metadata = metadata or {}
    if isinstance(prompt, list):
        messages = list(prompt)
    else:
        messages = [{"role": "user", "content": _as_text(prompt)}]
    tool_schemas = resolve_tool_schemas(metadata)
    valid_tool_names = {str(tool.get("function", {}).get("name") or "") for tool in tool_schemas if tool.get("function")}
    if not messages or messages[0].get("role") != "system":
        messages.insert(0, {"role": "system", "content": agent_system_prompt(tool_schemas)})

    simulator = None
    real_env = None
    if os.environ.get("AGENTIC_RL_USE_WORLD_MODEL", "0") not in {"0", "false", "no", "off", ""}:
        simulator = AWMWorldModelSimulator()
    elif os.environ.get("AGENTIC_RL_AWM_MCP_URL"):
        real_env = AWMRealEnvironmentClient(os.environ["AGENTIC_RL_AWM_MCP_URL"])

    client = AsyncOpenAI(base_url=f"{base_url.rstrip('/')}/v1", api_key="EMPTY", timeout=DEFAULT_TIMEOUT, http_client=httpx.AsyncClient(trust_env=False))
    turns = 0
    total_tool_calls = 0
    final_answer = ""
    final_turn = False
    invalid_tool_calls: list[dict[str, Any]] = []
    world_model_calls: list[dict[str, Any]] = []
    turn_tool_call_counts: list[int] = []

    try:
        while turns < DEFAULT_MAX_TURNS or final_turn:
            turns += 1
            tool_choice = None
            if tool_schemas:
                tool_choice = "none" if final_turn else "auto"
            payload = {
                "model": request_kwargs.get("model", "default"),
                "messages": messages,
                "tools": tool_schemas or None,
                "tool_choice": tool_choice,
            }
            extra_body: dict[str, Any] = {}
            for key, value in request_kwargs.items():
                if key in {"model", "messages"} or value is None:
                    continue
                if key in _SGLANG_EXTRA_BODY_KEYS:
                    extra_body[key] = value
                else:
                    payload[key] = value
            if extra_body:
                payload["extra_body"] = {**payload.get("extra_body", {}), **extra_body}
            payload = {k: v for k, v in payload.items() if v is not None}
            response = await client.chat.completions.create(**payload)
            assistant = response.choices[0].message
            content = _as_text(assistant.content)
            cleaned, parsed = parse_tool_calls(content, total_tool_calls)
            structured_tool_calls = _normalize_tool_calls(getattr(assistant, "tool_calls", None) or [])
            if not any((call.get("function") or {}).get("name") for call in structured_tool_calls):
                structured_tool_calls = []
            tool_calls = structured_tool_calls or parsed
            turn_tool_call_counts.append(len(tool_calls))
            if len(tool_calls) > DEFAULT_MAX_TOOL_CALLS_PER_TURN:
                tool_calls = tool_calls[:DEFAULT_MAX_TOOL_CALLS_PER_TURN]
            messages.append(_assistant_message(cleaned, tool_calls))
            if not tool_calls:
                final_answer = _strip_thinking(content or cleaned)
                break
            if final_turn:
                break
            simulation_messages = list(messages) if simulator is not None else None
            tool_responses = []
            for index, tool_call in enumerate(tool_calls):
                function = tool_call.get("function", {})
                name = str(function.get("name") or "")
                raw_args = function.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        arguments = json.loads(raw_args)
                    except Exception:
                        arguments = {}
                else:
                    arguments = raw_args or {}
                if name not in valid_tool_names:
                    observation = json.dumps({"error": f"unknown tool in current tool domain: {name}"}, ensure_ascii=False)
                    invalid_tool_calls.append({"turn": turns, "call_index": index, "name": name})
                elif simulator is not None:
                    try:
                        observation, record = await simulator.simulate_tool_calls(simulation_messages, [tool_call], tool_schemas)
                    except Exception as exc:  # noqa: BLE001
                        observation = json.dumps(
                            {"error": f"world model simulation failed: {type(exc).__name__}: {exc}"},
                            ensure_ascii=False,
                        )
                        record = {
                            "message": observation,
                            "base_url": "",
                            "simulation_error": str(exc),
                        }
                    record.update({"turn": turns, "call_index": index})
                    world_model_calls.append(record)
                elif real_env is not None:
                    try:
                        observation = await real_env.call(name, arguments)
                    except Exception as exc:  # noqa: BLE001
                        observation = json.dumps(
                            {"error": f"real environment call failed: {type(exc).__name__}: {exc}"},
                            ensure_ascii=False,
                        )
                        invalid_tool_calls.append({"turn": turns, "call_index": index, "name": name, "error": str(exc)})
                else:
                    observation = json.dumps({"error": "no world-model or real AWM environment configured"})
                    invalid_tool_calls.append({"turn": turns, "call_index": index, "name": name})
                tool_call_id = tool_call.get("id") or f"call_{turns}_{index}"
                tool_responses.append((tool_call_id, name, observation))
                total_tool_calls += 1
            for tool_call_id, name, observation in tool_responses:
                messages.append({"role": "tool", "tool_call_id": tool_call_id, "name": name, "content": observation})
            if turns >= DEFAULT_MAX_TURNS:
                final_turn = True
        return {
            "messages": messages,
            "final_answer": final_answer,
            "final_assistant_text": final_answer,
            "agent_metrics": {
                "turns": turns,
                "tool_calls": total_tool_calls,
                "invalid_tool_calls": len(invalid_tool_calls),
                "turn_tool_call_counts": turn_tool_call_counts,
            },
            "turn_tool_call_counts": turn_tool_call_counts,
            "invalid_tool_calls": invalid_tool_calls,
            "world_model_calls": world_model_calls,
        }
    finally:
        if simulator is not None:
            await simulator.aclose()
        if real_env is not None:
            await real_env.aclose()
        await client.close()
