"""Complement-run world-model prompt builders.

The previous AWM loop already uses dynamic natural-language tool descriptions
and a tool reference. This module keeps that shape but tightens the tool
reference for the larger complement scenarios (up to ~87 tools), so the world
model prompt stays compact while each current action is still rendered as
natural language plus an explicit call.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SIM_RL_ROOT = Path(__file__).resolve().parent.parent / "sim_rl"
if str(SIM_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_RL_ROOT))

from awm_rl.prompts import (
    ACTION_MARKER,
    OBSERVATION_MARKER,
    format_call,
    format_world_user_prompt,
    strip_marker,
    tool_display_name,
    tool_purpose,
)

MAX_TOOL_REFERENCE_CHARS = 8000


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _parse_arguments(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return raw
    return raw or {}


def compact_action_reference(tool_schemas: list[dict[str, Any]]) -> str:
    """Return a bounded natural-language reference of available tools."""
    entries = [
        f"- `{tool_display_name(schema)}`: {tool_purpose(schema)}"
        for schema in sorted(tool_schemas, key=tool_display_name)
    ]
    lines = ["## Tool reference", ""]
    used = 0
    kept = 0
    for entry in entries:
        cost = len(entry) + 1
        if used + cost > MAX_TOOL_REFERENCE_CHARS and kept > 0:
            omitted = len(entries) - kept
            lines.append(f"...[{omitted} more tools omitted from reference]")
            break
        lines.append(entry)
        used += cost
        kept += 1
    return "\n".join(lines)


def complement_world_system_prompt(tool_schemas: list[dict[str, Any]], stable_key: str = "") -> str:
    variants = [
        (
            "Role: You are a state-transition language world model for the stateful "
            "MCP tool-use environment.\n\n"
            "Use the current goal, prior observations, and the current natural-language "
            "action to simulate the next observation exactly once.\n\n"
            "The Tool reference below is the task-local action vocabulary. "
            "Treat the referenced tool name and arguments as the only state mutation."
        ),
        (
            "Role: You are the simulator side of a language world model for the stateful "
            "MCP tool-use environment.\n\n"
            "The acting agent has selected one tool action. Predict the post-action "
            "observation from the goal, history, and current action.\n\n"
            "Use the Tool reference below to resolve tool semantics. "
            "Do not plan or take further actions."
        ),
    ]
    digest = 0
    for char in stable_key or "":
        digest = (digest * 131 + ord(char)) & 0xFFFFFFFF
    base = variants[digest % len(variants)]
    return base + "\n\n" + compact_action_reference(tool_schemas)


def complement_natural_action(name: str, raw_args: Any, tool_schemas: list[dict[str, Any]]) -> str:
    schema = next((tool for tool in tool_schemas if tool_display_name(tool) == name), None)
    purpose = tool_purpose(schema) if schema else f"perform the {name} action"
    args = _parse_arguments(raw_args)
    lines = [
        f"Current action: call `{name}` to {purpose}.",
        "Interpret this as a single state transition and return the resulting observation.",
    ]
    if isinstance(args, dict) and args:
        lines.append("- Arguments:")
        for key, value in args.items():
            lines.append(f"  - `{key}` = {_json(value)}")
    else:
        lines.append("- Arguments: none.")
    lines.extend(["- Exact call:", "```text", format_call(name, args), "```"])
    return "\n".join(lines)


def complement_action_block(tool_calls: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for call in tool_calls:
        function = call.get("function", {})
        name = str(function.get("name") or call.get("name") or "")
        blocks.append(
            complement_natural_action(
                name,
                function.get("arguments", call.get("arguments", {})),
                tool_schemas,
            )
        )
    return ACTION_MARKER + "\n" + "\n\n".join(blocks)


def complement_world_user_prompt(
    prefix: str,
    completed_turns: list[tuple[str, str]],
    current_action: str,
) -> str:
    """Reuse the prior turn layout while the action text is already specialized."""
    return format_world_user_prompt(prefix, completed_turns, current_action)


__all__ = [
    "ACTION_MARKER",
    "OBSERVATION_MARKER",
    "complement_action_block",
    "complement_natural_action",
    "complement_world_system_prompt",
    "complement_world_user_prompt",
    "format_world_user_prompt",
    "strip_marker",
]
