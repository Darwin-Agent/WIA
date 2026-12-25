"""World-model prompt and action-format helpers for the android domain.

This module is the subset of the android world-model prompt layer that the
inference-lookahead runners use: tool-call rendering, natural-language action
blocks, the world-model system prompt and the turn-marker prompt layout."""

from __future__ import annotations

import json
import re

from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

CONFIG_PATH = ROOT / "domain_config.json"

ACTION_MARKER = "###[Action]"

OBSERVATION_MARKER = "###[Observation]"

GOAL_MARKER = "###[Goal]"

RECENT_OBSERVATION_MARKER = "###[Recent Observation]"

ACTION_PURPOSES: dict[str, str] = {
    "bash": "execute a shell command in the terminal or task workspace",
    "shell_exec": "execute a shell command in the SWE task environment",
    "execute_bash": "run a bash command in the current software-engineering workspace",
    "str_replace_editor": "inspect or edit files with a structured string-replacement editor",
    "browser.search": "search the web or retrieval index for relevant documents",
    "browser.open": "open a search result, URL, or document section for reading",
    "browser.find": "find matching text within the currently opened browser document",
    "browser_click": "click a web page element identified by its element payload",
    "browser_textInput": "type text into a web page input element",
    "browser_scroll": "scroll the browser viewport by x/y deltas",
    "browser_load": "load a browser URL directly",
    "browser_submit": "submit a form or actionable browser element",
    "browser_hover": "hover over a browser element to reveal or inspect UI state",
    "browser_paste": "paste text into a browser element",
    "click": "click or tap the target UI element or screen coordinate",
    "fill": "fill a web form field with a value",
    "select_option": "select one or more options in a web control",
    "hover": "hover over a web element",
    "keyboard_press": "press a keyboard key in the browser or UI",
    "goto": "navigate directly to a URL",
    "go_back": "go back in browser history",
    "new_tab": "open a new browser tab",
    "tab_focus": "switch focus to a browser tab by index",
    "open_app": "open an Android application by name",
    "input_text": "enter text into the currently focused Android field",
    "keyboard_enter": "press the Enter key on the Android keyboard",
    "navigate_back": "perform Android back navigation",
    "navigate_home": "navigate to the Android home screen",
    "long_press": "long-press a screen coordinate",
    "double_tap": "double-tap the target UI element or screen coordinate",
    "swipe": "swipe the visible Android screen or target element in a direction",
    "answer": "submit the final answer text for the Android task",
    "status": "mark the Android World episode as complete or infeasible",
    "unknown": "reserved Android World action placeholder",
    "wait": "wait for the environment or UI to settle",
    "scroll": "scroll the visible page, app, or viewport",
    "key_press": "press a keyboard key, optionally with modifiers",
    "hotkey": "press a key combination such as Ctrl+C or Alt+Tab",
    "mouse_move": "move the mouse pointer by a delta",
    "mouse_up": "release a mouse button",
    "drag_drop": "drag from one point toward another point or distance",
    "call_tool": "call an MCP tool by name with a structured argument object",
    "list_tools": "list available MCP tools before selecting a specific tool",
    "submit_final_answer": "submit the final answer for the task",
}

PARAMETER_PURPOSES: dict[str, str] = {
    "command": "the shell/editor command text to execute",
    "cwd": "the working directory in which to execute the command",
    "timeout_sec": "maximum command runtime in seconds before termination",
    "timeout": "maximum execution time before termination",
    "duration": "interaction duration or wait time",
    "keystrokes": "terminal keystrokes to send, including newlines when present",
    "code": "source code to execute",
    "source": "cell or code source text",
    "sql": "SQL query text",
    "query": "search, SQL, or API query text",
    "url": "target URL to open or fetch",
    "path": "file, notebook, repository, or object path",
    "filename": "target file name",
    "content": "text or binary content to write or submit",
    "file_text": "full replacement file content",
    "old_str": "existing text that should be replaced exactly",
    "new_str": "new text that should replace old_str",
    "insert_line": "line number after which new text should be inserted",
    "view_range": "line range to inspect in a file",
    "index": "zero- or one-based position/index depending on the tool context",
    "cell_type": "notebook cell type, such as code or markdown",
    "x": "horizontal screen coordinate",
    "y": "vertical screen coordinate",
    "delta": "scroll or pointer movement delta",
    "delta_x": "horizontal scroll delta",
    "delta_y": "vertical scroll delta",
    "scrollX": "horizontal browser scroll delta",
    "scrollY": "vertical browser scroll delta",
    "direction": "scroll direction such as up/down/left/right",
    "button": "mouse button name, such as left or right",
    "modifiers": "keyboard modifier keys such as Ctrl, Shift, Alt, or Meta",
    "key": "keyboard key to press",
    "combo": "combined hotkey representation",
    "from": "drag starting point",
    "to": "drag target point",
    "drag_distance": "distance to drag when no explicit target is supplied",
    "duration_ms": "drag or press duration in milliseconds",
    "text": "text to type or insert",
    "value": "value to put into the target control",
    "pasted": "text to paste",
    "answer": "final answer text",
    "tool_name": "MCP tool name",
    "arguments": "MCP tool argument object",
    "pattern": "search pattern",
    "table": "warehouse table name",
    "table_name": "table name",
    "sql": "SQL query text",
    "expression": "arithmetic expression to evaluate",
    "owner": "repository or resource owner",
    "repo": "repository name",
    "branch": "branch name",
    "ticker": "financial instrument ticker",
    "start_date": "inclusive start date",
    "end_date": "inclusive end date",
    "interval": "data interval",
    "limit": "maximum number of returned rows",
    "warehouse": "warehouse name",
    "element": "target element snapshot / selector payload",
    "bid": "browser element reference id",
    "options": "selected option values",
    "app_name": "application name",
    "goal_status": "whether the episode is complete or infeasible",
    "clear_text": "whether to clear the current text field before typing",
    "scroll_percent": "fraction of the viewport to scroll",
    "swipe_percent": "fraction of the screen or target element to swipe",
    "start_position": "drag start coordinate",
    "end_position": "drag end coordinate",
    "touch_xy": "touch coordinate",
    "lift_xy": "lift coordinate",
    "press_duration": "press duration in milliseconds",
    "keycode": "Android keycode",
}

TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.IGNORECASE | re.DOTALL)

def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

def json_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

def parse_arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value

def _split_top_level(text: str, delimiter: str = ",") -> list[str]:
    """Split text on delimiter while ignoring JSON strings and nested brackets."""
    parts: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    escaped = False
    for idx, char in enumerate(text):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
        elif char in "[{(":
            depth += 1
        elif char in "]})":
            depth -= 1
        elif char == delimiter and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts

def format_call(name: str, args: Any) -> str:
    args = parse_arguments(args)
    if args is None or args == {}:
        return f"{name}()"
    if isinstance(args, list):
        return f"{name}(arguments={json_value(args)})"
    if not isinstance(args, dict):
        return f"{name}(arguments={json_value(args)})"
    parts = [f"{key}={json_value(value)}" for key, value in args.items()]
    return f"{name}(" + ", ".join(parts) + ")"

def extract_tool_calls(content: str) -> list[tuple[str, Any]]:
    text = content or ""
    blocks = TOOL_CALL_BLOCK_RE.findall(text)
    calls: list[tuple[str, Any]] = []
    if blocks:
        for block in blocks:
            inner = block[len("<tool_call>"):-len("</tool_call>")]
            try:
                obj = json.loads(inner)
            except Exception:
                continue
            name = str(obj.get("name") or obj.get("function") or "")
            args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
            calls.append((name, args))
    if calls:
        return calls
    # Fallback: compact tool_name(...) syntax, including nested JSON args.
    for match in re.finditer(r"([A-Za-z_][\w.]*)\s*\(", text):
        name = match.group(1)
        open_idx = match.end() - 1
        depth = 0
        quote: str | None = None
        escaped = False
        close_idx: int | None = None
        for idx in range(open_idx, len(text)):
            char = text[idx]
            if quote is not None:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
                continue
            if char in {'"', "'"}:
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close_idx = idx
                    break
        if close_idx is None:
            continue
        body = text[open_idx + 1 : close_idx].strip()
        args: Any = {}
        if body:
            for part in _split_top_level(body):
                part = part.strip()
                if "=" not in part:
                    continue
                key, raw = part.split("=", 1)
                value = raw.strip()
                try:
                    value = json.loads(value)
                except Exception:
                    pass
                args[key.strip()] = value
        calls.append((name, args))
    return calls

def collect_action_names(messages: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for message in messages:
        if message.get("role") != "user":
            continue
        content = str(message.get("content") or "")
        for block in content.split(ACTION_MARKER)[1:]:
            for name, _args in extract_tool_calls(block):
                names.add(name)
    return names

def action_to_natural_language(call: str, config: dict[str, Any]) -> str:
    calls = extract_tool_calls(call)
    if not calls:
        return call
    sections: list[str] = []
    for name, raw_args in calls:
        args = parse_arguments(raw_args)
        if isinstance(args, dict):
            args = normalize_action_args(name, args, config)
        purpose = ACTION_PURPOSES.get(name, "perform the action")
        lines = [f"Use `{name}` to {purpose}.", "- This advances the task or changes state."]
        if isinstance(args, dict) and args:
            lines.append("- Args:")
            for key, value in args.items():
                meaning = PARAMETER_PURPOSES.get(key, "")
                suffix = f" ({meaning})" if meaning else ""
                lines.append(f"  - `{key}`={json_value(value)};{suffix}")
        else:
            lines.append("- Args: none.")
        lines.append("- Call:")
        lines.append("```text")
        lines.append(format_call(name, args))
        lines.append("```")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)

def normalize_action_args(name: str, args: Any, config: dict[str, Any]) -> Any:
    if not isinstance(args, dict):
        return args
    out = dict(args)
    for key, default in (config.get("action_defaults") or {}).get(name, {}).items():
        out.setdefault(key, default)
    return out

def build_system_prompt(
    config: dict[str, Any],
    messages: list[dict[str, Any]],
    stable_key: str,
) -> str:
    action_names = collect_action_names(messages)
    role_variants = config.get("system_prompt_variants") or ["Role: You are a language world model."]
    digest = 0
    for char in stable_key or "":
        digest = (digest * 131 + ord(char)) & 0xFFFFFFFF
    variant = role_variants[digest % len(role_variants)]
    prompt = variant.format(
        domain_label=config.get("domain_label", config["domain"]),
        action_semantics=config.get("action_semantics", "apply the recorded action exactly once."),
        state_desc=config.get("state_desc", "preserve relevant state."),
        observation_style=config.get("observation_style", "environment-native text."),
    )
    if action_names:
        lines = [prompt, "", "## Action reference", ""]
        for name in sorted(action_names):
            purpose = ACTION_PURPOSES.get(name, "perform the action")
            lines.append(f"- `{name}`: {purpose}.")
        prompt = "\n".join(lines)
    return prompt

def strip_sep(text: str) -> str:
    return text[:-1] if text.endswith("\n") else text

def format_prompt_with_turn_markers(
    prefix: str,
    selected: list[tuple[str, str]],
    current_action: str,
) -> str:
    first_action = selected[0][0] if selected else current_action
    first_parts = [strip_sep(prefix)] if prefix else []
    first_parts.append(strip_sep(first_action))
    parts = ["**Turn 1 User**\n" + "\n".join(first_parts)]
    for index, (action, observation) in enumerate(selected):
        if index == 0:
            parts.append("\n**Turn 1 Assistant**\n" + strip_sep(observation))
        else:
            turn = index + 1
            parts.append(f"\n**Turn {turn} User**\n" + strip_sep(action))
            parts.append(f"\n**Turn {turn} Assistant**\n" + strip_sep(observation))
    if selected:
        current_turn = len(selected) + 1
        parts.append(f"\n**Turn {current_turn} User**\n" + strip_sep(current_action))
    return "".join(parts)

