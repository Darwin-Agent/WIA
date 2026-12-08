#!/usr/bin/env python3
"""Convert simulation-SFT trajectories into agentic SFT text JSONL.

The output uses the same Qwen3-Coder inline XML tool format as the other
agentic SFT datasets:

- system prompt is the MCP RL ``agent_system_prompt`` for the task's dynamic
  tool domain plus the OpenAI tool JSON schemas in a ``<tools>`` block.
- assistant tool turns are ``<think>...</think>`` followed by
  ``<tool_call><function=...><parameter=...>...</parameter></function></tool_call>``.
- observations are user messages containing ``<tool_response name=...>``.
- final assistant turns keep the original final answer text.

Default filtering keeps trajectories whose LLM judge score is at least 3.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
SIM_RL_ROOT = SCRIPT_DIR.parent / "sim_rl"
if str(SIM_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_RL_ROOT))

from awm_rl.agent import parse_tool_calls  # noqa: E402
from awm_rl.prompts import agent_system_prompt  # noqa: E402
from awm_rl.tool_catalog import resolve_tool_schemas  # noqa: E402

IM_END = "<|im_end|>"
IM_END_TOKEN_ID = 248046

DEFAULT_INPUT = SCRIPT_DIR / "outputs" / "trajectories" / "trajectories.jsonl"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs" / "sim_sft_agent_messages.jsonl"
DEFAULT_MIN_JUDGE_SCORE = 3

_TOOL_RESPONSE_RE = re.compile(
    r"<tool_response(?:\s+name=(?P<name>[^>]+))?>(?P<body>.*?)</tool_response>",
    re.IGNORECASE | re.DOTALL,
)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.IGNORECASE | re.DOTALL)


def read_jsonl(path: Path, limit: int | None = None):
    with path.open("r", encoding="utf-8") as source:
        for index, line in enumerate(source):
            if limit is not None and index >= limit:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        return parsed if isinstance(parsed, dict) else {"_raw": raw}
    return {}


def _parameter_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def _has_think(text: str) -> bool:
    return "<think>" in text and "</think>" in text


def _clean_tool_call_text(text: str) -> str:
    return _TOOL_CALL_BLOCK_RE.sub("", text or "").strip()


def _tool_calls_from_message(message: dict[str, Any]) -> list[dict[str, Any]]:
    native = message.get("tool_calls")
    if isinstance(native, list) and native:
        return list(native)
    return []


def _normalize_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        if not isinstance(function, dict):
            function = {}
        name = function.get("name") or call.get("name")
        if not name:
            continue
        normalized.append(
            {
                "id": call.get("id") or f"call_{len(normalized) + 1}",
                "type": call.get("type") or "function",
                "function": {
                    "name": str(name),
                    "arguments": _parse_arguments(function.get("arguments", call.get("arguments", {}))),
                },
            }
        )
    return normalized


def build_system_prompt(tool_schemas: list[dict[str, Any]]) -> str:
    tools_json = "\n".join(
        json.dumps(tool, ensure_ascii=False, separators=(",", ":")) for tool in tool_schemas
    )
    base = agent_system_prompt(tool_schemas)
    if not tool_schemas:
        tools_block = "<tools>\n</tools>"
    else:
        tools_block = f"<tools>\n{tools_json}\n</tools>"
    return (
        base
        + "\n\n# Tools\n\nYou have access to the following functions:\n\n"
        + tools_block
        + "\n\n"
        + "For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:\n\n"
        + "<tool_call>\n"
        + '{"name": "<function-name>", "arguments": <args-json-object>}\n'
        + "</tool_call>\n\n"
        + "<IMPORTANT>\n"
        + "Reminder:\n"
        + "- Call at most one tool in this assistant turn. If you emit more than one tool call or action, "
        + "only the first call is executed and all remaining calls are ignored.\n"
        + "- After the returned tool result, you may call one tool in the next turn.\n"
        + "- arguments must be a valid JSON object.\n"
        + "- Do not put explanation after the closing </tool_call>.\n"
        + "</IMPORTANT>"
    )


def build_tool_call(call: dict[str, Any]) -> str:
    function = call.get("function") or {}
    name = str(function.get("name") or call.get("name") or "tool")
    arguments = _parse_arguments(function.get("arguments", call.get("arguments", {})))
    json_arguments = {key: value for key, value in arguments.items() if key != "_raw"}
    return (
        "<tool_call>\n"
        + json.dumps(
            {"name": name, "arguments": json_arguments},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
        "</tool_call>"
    )


def build_assistant_content(
    message: dict[str, Any],
    *,
    parse_content: bool = True,
) -> tuple[str, int]:
    raw_content = as_text(message.get("content", "")).strip()
    cleaned = _clean_tool_call_text(raw_content)
    calls = _normalize_calls(_tool_calls_from_message(message))

    if parse_content and raw_content and not calls:
        try:
            cleaned, parsed_calls = parse_tool_calls(raw_content)
        except Exception:
            parsed_calls = []
        calls = _normalize_calls(parsed_calls)

    if not calls:
        return raw_content or "<think></think>", 0

    if not cleaned:
        cleaned = "<think></think>"
    elif not _has_think(cleaned):
        cleaned = f"<think>\n{cleaned}\n</think>"

    tool_xml = "\n\n".join(build_tool_call(call) for call in calls)
    return f"{cleaned}\n\n{tool_xml}", len(calls)


def _extract_world_model_text(text: str) -> str:
    """Unwrap the sampled world-model observation and return its ``text`` field.

    If the observation is not a JSON object with a ``text`` field, return the
    original text unchanged so a malformed response does not become empty.
    """
    stripped = text.strip()
    if not stripped:
        return text
    try:
        outer = json.loads(stripped)
    except json.JSONDecodeError:
        return text
    if isinstance(outer, dict) and "text" in outer:
        value = outer.get("text")
        if value is None:
            return text
        return as_text(value).strip()
    return text


def _should_unwrap_world_model(seed_key: str) -> bool:
    """Deterministically choose the trajectory-level response mode.

    The mode is stable across reruns for the same ``task_id`` and ``attempt``:
    - True: every tool response in this trajectory is unwrapped to ``text``.
    - False: every tool response keeps the raw world-model return.
    """
    return random.Random(seed_key).random() < 0.5


def tool_response_blocks(
    content: Any,
    fallback_name: str | None = None,
    *,
    unwrap_world_model: bool = False,
) -> list[tuple[str, str]]:
    text = as_text(content).strip()
    if not text:
        return []
    if unwrap_world_model:
        text = _extract_world_model_text(text)
    matches = list(_TOOL_RESPONSE_RE.finditer(text))
    if not matches:
        return [(fallback_name or "tool", text)]
    blocks: list[tuple[str, str]] = []
    for match in matches:
        name = (match.group("name") or fallback_name or "tool").strip()
        blocks.append((name, match.group("body").strip()))
    return blocks


def build_tool_response_message(blocks: list[tuple[str, str]]) -> dict[str, Any]:
    parts: list[str] = []
    for name, content in blocks:
        parts.append(f"<tool_response name={name}>\n{content}\n</tool_response>")
    return {"role": "user", "content": "\n".join(parts), "loss": False}


def convert_record(
    record: dict[str, Any],
    *,
    source_run: str,
) -> Optional[dict[str, Any]]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return None

    task_id = str(record.get("task_id") or record.get("data_id") or "")
    if not task_id:
        return None
    attempt = int(record.get("attempt") or 1)
    unwrap_world_model = _should_unwrap_world_model(f"{task_id}:{attempt}")

    metadata_for_tools = {
        "scenario": record.get("scenario"),
        "tool_domain": record.get("tool_domain"),
    }
    tool_schemas = resolve_tool_schemas(metadata_for_tools)
    system_prompt = build_system_prompt(tool_schemas)

    out_messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt, "loss": False}
    ]
    pending_tool_responses: list[tuple[str, str]] = []

    def flush_tool_responses() -> None:
        if pending_tool_responses:
            out_messages.append(build_tool_response_message(pending_tool_responses))
            pending_tool_responses.clear()

    first_user_seen = False
    encoded_tool_calls = 0
    for message in messages:
        role = str(message.get("role") or "").lower()
        content = message.get("content")

        if role == "system":
            continue

        if role == "user":
            if not first_user_seen:
                first_user_seen = True
                flush_tool_responses()
                text = as_text(content).strip()
                if text:
                    out_messages.append({"role": "user", "content": text, "loss": False})
                continue
            pending_tool_responses.extend(tool_response_blocks(content))
            continue

        if role == "assistant":
            flush_tool_responses()
            text, tool_call_count = build_assistant_content(message)
            encoded_tool_calls += tool_call_count
            out_messages.append({"role": "assistant", "content": text, "loss": True})
            continue

        if role == "tool":
            name = str(message.get("name") or "tool")
            pending_tool_responses.extend(
                tool_response_blocks(
                    content,
                    name,
                    unwrap_world_model=unwrap_world_model,
                )
            )
            continue

    flush_tool_responses()

    if len(out_messages) < 3:
        return None

    judge_score = record.get("judge_score")
    metadata = {
        "conversion": "mcp_agent_sft_text_messages",
        "tool_call_format": "json_in_xml_assistant",
        "tool_response_role": "user",
        "tool_response_format": "consecutive <tool_response name=...>...</tool_response> blocks merged in one user message",
        "tool_response_extraction": "unwrapped_text" if unwrap_world_model else "raw_world_model",
        "loss_rule": "assistant=True,user=False,system=False",
        "tools": tool_schemas,
        "stop": [IM_END],
        "stop_token_ids": [IM_END_TOKEN_ID],
        "scenario": record.get("scenario"),
        "domain": record.get("domain"),
        "judge_score": judge_score,
        "judge_label": record.get("judge_label"),
        "judge_reward": record.get("judge_reward"),
        "turns": record.get("turns"),
        "total_tool_calls": record.get("total_tool_calls"),
        "encoded_tool_calls": encoded_tool_calls,
        "termination_reason": record.get("termination_reason"),
        "status": record.get("status"),
        "source_run": source_run,
    }
    return {
        "messages": out_messages,
        "qid": task_id,
        "sample_id": f"mcp_sft_{task_id}_attempt{attempt:03d}",
        "judge": judge_score,
        "dataset": "mcp",
        "source_run": source_run,
        "trajectory_len": int(record.get("total_tool_calls") or 0),
        "source": "simulation/sim_sft/outputs/trajectories",
        "metadata": metadata,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-run", default="sim_sft_trajectories")
    parser.add_argument("--min-judge-score", type=float, default=DEFAULT_MIN_JUDGE_SCORE)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    dropped: dict[str, int] = {}
    with args.output.open("w", encoding="utf-8") as sink:
        for record in read_jsonl(args.input, args.limit):
            raw_score = record.get("judge_score")
            try:
                score = float(raw_score) if raw_score is not None else None
            except (TypeError, ValueError):
                score = None
            if score is None:
                if args.min_judge_score > 0:
                    dropped["judge_score_below_threshold"] = dropped.get("judge_score_below_threshold", 0) + 1
                    continue
            elif score < args.min_judge_score:
                dropped["judge_score_below_threshold"] = dropped.get("judge_score_below_threshold", 0) + 1
                continue
            converted = convert_record(record, source_run=args.source_run)
            if converted is None:
                dropped["unconvertible"] = dropped.get("unconvertible", 0) + 1
                continue
            sink.write(json.dumps(converted, ensure_ascii=False) + "\n")
            written += 1
            if written % 1000 == 0:
                print(f"written={written} dropped={sum(dropped.values())}", file=sys.stderr, flush=True)

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "written": written,
        "dropped": dropped,
        "min_judge_score": args.min_judge_score,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
