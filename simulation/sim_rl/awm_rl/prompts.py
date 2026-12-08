"""Prompt and action-format builders for dynamic AWM tool domains.

All prompts are constructed from the tools belonging to one task environment.
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from awm_rl.domain_config import DOMAIN_CONFIG

ACTION_MARKER = "###[Action]"
OBSERVATION_MARKER = "###[Observation]"
GOAL_MARKER = "###[Goal]"

_FALLBACK_PURPOSES = {
    "list_tools": "list the tools available in the current environment",
    "call_tool": "invoke a named MCP tool with a JSON argument object",
    "submit_final_answer": "submit the final answer for the task",
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def tool_display_name(schema: dict[str, Any]) -> str:
    return str(schema.get("function", {}).get("name") or schema.get("name") or "tool")


def tool_purpose(schema: dict[str, Any]) -> str:
    name = tool_display_name(schema)
    function = schema.get("function", {})
    desc = _clean_text(function.get("description") or schema.get("description") or "")
    return _FALLBACK_PURPOSES.get(name, desc or f"perform the {name} action")


def _format_parameter(name: str, prop: dict[str, Any], required: bool) -> str:
    ptype = str(prop.get("type") or "string")
    desc = _clean_text(prop.get("description") or "")
    suffix = " (required)" if required else " (optional)"
    line = f"- `{name}`: {ptype}{suffix}"
    if desc:
        line += f" — {desc}"
    return line


def tool_natural_language_doc(schema: dict[str, Any]) -> str:
    name = tool_display_name(schema)
    function = schema.get("function", {})
    params = function.get("parameters") or schema.get("parameters") or {}
    properties = params.get("properties") or {}
    required = set(params.get("required") or [])
    lines = [
        f"### `{name}`",
        f"- Purpose: {tool_purpose(schema)}",
        "- Parameters:",
    ]
    if properties:
        for key, spec in properties.items():
            lines.append(_format_parameter(str(key), spec, key in required))
    else:
        lines.append("- none")
    return "\n".join(lines)


def agent_system_prompt(tool_schemas: list[dict[str, Any]]) -> str:
    """Dynamically register only the tools in the current task environment."""
    if not tool_schemas:
        docs = "No environment-specific tools are available. Answer directly from the user request; do not call any tool."
        names = "none"
    else:
        docs = "\n\n".join(tool_natural_language_doc(t) for t in tool_schemas)
        names = ", ".join(f"`{tool_display_name(t)}`" for t in tool_schemas)
    return (
        "You are a helpful MCP tool-use agent operating in one task environment.\n"
        f"Available tools: {names}.\n\n"
        "Use the tools to complete the user task. Call at most one tool per assistant turn. "
        "If you emit more than one tool call in one assistant turn, only the first call is executed "
        "and the remaining calls are ignored. "
        "After a tool observation is returned, decide whether to call another tool or to answer.\n\n"
        "Tool registry:\n"
        f"{docs}\n\n"
        "Final answer: once enough information has been gathered, answer the user's question directly. "
        "State the requested result explicitly and do not include tool-call blocks."
    )


def action_reference(tool_schemas: list[dict[str, Any]]) -> str:
    if not tool_schemas:
        return ""
    lines = ["## Action reference", ""]
    for schema in sorted(tool_schemas, key=tool_display_name):
        name = tool_display_name(schema)
        lines.append(f"- `{name}`: {tool_purpose(schema)}")
    return "\n".join(lines)


def world_system_prompt(tool_schemas: list[dict[str, Any]], stable_key: str = "") -> str:
    cfg = DOMAIN_CONFIG
    variants = cfg.get("system_prompt_variants") or []
    if not variants:
        variants = ["Role: You are a language world model."]
    digest = 0
    for ch in stable_key or "":
        digest = (digest * 131 + ord(ch)) & 0xFFFFFFFF
    base = variants[digest % len(variants)].format(
        domain_label=cfg.get("domain_label", cfg.get("domain", "MCP")),
        action_semantics=cfg.get("action_semantics", "apply the recorded action exactly once."),
        state_desc=cfg.get("state_desc", "preserve relevant state."),
        observation_style=cfg.get("observation_style", "environment-native text."),
    )
    ref = action_reference(tool_schemas)
    return base if not ref else base + "\n\n" + ref


def format_call(name: str, args: Any) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    if args is None or args == {}:
        return f"{name}()"
    if not isinstance(args, dict):
        return f"{name}(arguments={_json(args)})"
    parts = [f"{key}={_json(value)}" for key, value in args.items()]
    return f"{name}(" + ", ".join(parts) + ")"


def natural_action(name: str, raw_args: Any, tool_schemas: list[dict[str, Any]]) -> str:
    schema = next((t for t in tool_schemas if tool_display_name(t) == name), None)
    purpose = tool_purpose(schema) if schema else _FALLBACK_PURPOSES.get(name, "perform the action")
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except Exception:
            args = raw_args
    else:
        args = raw_args or {}
    lines = [f"Use `{name}` to {purpose}.", "- This advances the task or changes state."]
    if isinstance(args, dict) and args:
        lines.append("- Args:")
        for key, value in args.items():
            lines.append(f"  - `{key}`={_json(value)}")
    else:
        lines.append("- Args: none.")
    lines.append("- Call:")
    lines.append("```text")
    lines.append(format_call(name, args))
    lines.append("```")
    return "\n".join(lines)


def action_block(tool_calls: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for call in tool_calls:
        function = call.get("function", {})
        name = str(function.get("name") or call.get("name") or "")
        parts.append(natural_action(name, function.get("arguments", call.get("arguments", {})), tool_schemas))
    return ACTION_MARKER + "\n" + "\n\n".join(parts)


def strip_marker(text: str, marker: str) -> str:
    if marker in text:
        return text.split(marker, 1)[1].lstrip("\n").strip()
    return text.strip()


def format_world_user_prompt(
    prefix: str,
    completed_turns: list[tuple[str, str]],
    current_action: str,
) -> str:
    first_action = completed_turns[0][0] if completed_turns else current_action
    first_parts = [prefix.rstrip()] if prefix and prefix.rstrip() else []
    first_parts.append(first_action.rstrip())
    parts = ["**Turn 1 User**\n" + "\n".join(first_parts)]
    for index, (action, observation) in enumerate(completed_turns):
        if index == 0:
            parts.append("\n**Turn 1 Assistant**\n" + observation.rstrip())
        else:
            turn = index + 1
            parts.append(f"\n**Turn {turn} User**\n" + action.rstrip())
            parts.append(f"\n**Turn {turn} Assistant**\n" + observation.rstrip())
    if completed_turns:
        turn = len(completed_turns) + 1
        parts.append(f"\n**Turn {turn} User**\n" + current_action.rstrip())
    return "".join(parts)
