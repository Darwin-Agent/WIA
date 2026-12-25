#!/usr/bin/env python3
"""Run the AndroidWorld pull -> sample -> reward -> destroy loop.

Two sampling modes are supported:

* ``normal``: one policy sample is executed per turn.
* ``world_model``: the policy proposes several action batches, an Android
  world model predicts the next observation for each batch, and a selector
  chooses the batch that is then executed.

AndroidWorld tasks are discovered through the sandbox runtime Master, while
episode create/act/destroy requests can be pinned to one Worker with
``--worker-base-url``.

Every private endpoint, credential location and checkpoint path is a module
level global with a non-routable placeholder default; override it with the
matching environment variable or CLI flag before running.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs"
DEFAULT_ENVIRONMENT_ID = "android_world"

# Sandbox runtime endpoints (task catalog + episode create/act/destroy).
DEFAULT_MASTER_URL = os.environ.get(
    "SANDBOX_MASTER_URL", "http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>"
)
DEFAULT_WORKER_BASE_URL = os.environ.get(
    "ANDROID_WORLD_WORKER_BASE_URL", "http://<SANDBOX_WORKER_HOST>:<SANDBOX_WORKER_PORT>"
)

# Policy / selector service (OpenAI-compatible).
DEFAULT_API_BASE_URL = os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")
DEFAULT_MODEL = os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")
DEFAULT_API_KEY = os.environ.get("POLICY_API_KEY", "")
DEFAULT_KEY_FILE = Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))
DEFAULT_KEY_INDEX = int(os.environ.get("POLICY_API_KEY_INDEX", "1"))

# World model service (OpenAI-compatible, comma-separated base URL list).
DEFAULT_WORLD_MODEL_BASE_URLS = os.environ.get(
    "WORLD_MODEL_BASE_URLS", "http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1"
)
DEFAULT_WORLD_MODEL_MODEL = os.environ.get("WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")
DEFAULT_WORLD_MODEL_API_KEY = os.environ.get("WORLD_MODEL_API_KEY", "EMPTY")

TRANS_ANDROID_DIR = SCRIPT_DIR / "trans" / "android"
if str(TRANS_ANDROID_DIR) not in sys.path:
    sys.path.insert(0, str(TRANS_ANDROID_DIR))
import world_model_prompt as android_pipeline  # noqa: E402

ANDROID_WORLD_MODEL_CONFIG = android_pipeline.load_json(
    TRANS_ANDROID_DIR / "domain_config.json"
)

REQUESTS_PROXIES = {"http": None, "https": None}

_ACTIVE_EPISODES: set[str] = set()
_ACTIVE_LOCK = threading.Lock()
_STOP_EVENT = threading.Event()

ALLOWED_ACTION_TYPES = [
    "answer",
    "click",
    "double_tap",
    "drag_and_drop",
    "input_text",
    "keyboard_enter",
    "long_press",
    "navigate_back",
    "navigate_home",
    "open_app",
    "scroll",
    "status",
    "swipe",
    "unknown",
    "wait",
]

ANDROID_POINT_SCHEMA = {
    "type": "object",
    "properties": {
        "x": {"type": "number"},
        "y": {"type": "number"},
    },
    "required": ["x", "y"],
}

ANDROID_ACTION_OBJECT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action_type": {
            "type": "string",
            "enum": ALLOWED_ACTION_TYPES,
        },
        "index": {"type": "integer"},
        "x": {"type": "number"},
        "y": {"type": "number"},
        "text": {"type": "string"},
        "direction": {
            "type": "string",
            "enum": ["up", "down", "left", "right"],
        },
        "goal_status": {
            "type": "string",
            "enum": ["complete", "infeasible"],
        },
        "app_name": {"type": "string"},
        "keycode": {"type": "integer"},
        "clear_text": {"type": "boolean"},
        "scroll_percent": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
        },
        "swipe_percent": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
        },
        "start_position": ANDROID_POINT_SCHEMA,
        "end_position": ANDROID_POINT_SCHEMA,
        "touch_xy": ANDROID_POINT_SCHEMA,
        "lift_xy": ANDROID_POINT_SCHEMA,
        "press_duration": {"type": "integer"},
    },
    "required": ["action_type"],
}

ANDROID_ACTION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "android_action",
            "description": (
                "Execute one AndroidWorld action against the remote Android "
                "emulator and return the complete current accessibility tree. "
                "The action argument must be the complete inner action object "
                "documented in the system prompt."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": ANDROID_ACTION_OBJECT_SCHEMA,
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
]

ANDROID_SYSTEM_PROMPT = """You are an agent who can operate an Android phone on behalf of a user.
You receive the current Android accessibility tree / UI-element descriptions.

In tool-call mode, use the single android_action tool for every interaction and
put the complete inner action object in its "action" argument. In text mode,
return exactly one action as:

Reason: <one short reason>
Action: {"action_type": "<type>", ...}

Allowed AndroidWorld action_type values and fields:
- Complete: {"action_type": "status", "goal_status": "complete"}
- Infeasible: {"action_type": "status", "goal_status": "infeasible"}
- Answer: {"action_type": "answer", "text": "<answer_text>"}
- Click: {"action_type": "click", "index": <target_index>} or {"action_type": "click", "x": <x>, "y": <y>}
- Double tap: {"action_type": "double_tap", "index": <target_index>} or x/y coordinates
- Long press: {"action_type": "long_press", "index": <target_index>} or x/y coordinates
- Input text: {"action_type": "input_text", "text": "<text>", "index": <optional_target_index>, "clear_text": <optional_boolean>}
- Enter: {"action_type": "keyboard_enter"}
- Back: {"action_type": "navigate_back"}
- Home: {"action_type": "navigate_home"}
- Scroll: {"action_type": "scroll", "direction": "up|down|left|right", "index": <optional_target_index>, "scroll_percent": <optional_fraction>}
- Swipe: {"action_type": "swipe", "direction": "up|down|left|right", "index": <optional_target_index>, "swipe_percent": <optional_fraction>}
- Drag and drop: {"action_type": "drag_and_drop", "start_position": {"x": <x>, "y": <y>}, "end_position": {"x": <x>, "y": <y>}, "press_duration": <optional_ms>}
- Open app: {"action_type": "open_app", "app_name": "<name>"}
- Wait: {"action_type": "wait"}
- Unknown (reserved): {"action_type": "unknown"}

Rules:
- Use element indices exactly as shown in the current UI-element list.
- Tap actions may use either an element index or screen x/y coordinates, not neither.
- Prefer open_app instead of searching the app drawer when possible.
- Use input_text for text fields.
- If the goal is a question, output answer before status complete.
- Do not repeat the same action if it did not change the screen.
- When the requested state is already achieved, output status complete.
- Return only the Reason/Action block, no extra explanation.
- When using tool calls, you may return multiple android_action tool calls in
  one assistant turn; they will be executed in the order provided.
"""

SELECTOR_SYSTEM_PROMPT = """You are an expert next-step selector for an Android World agent.
You are given the original goal, a short history of real observations and actions, and several candidate next actions with world-model predicted observations.
Choose the single action most likely to complete the task correctly and efficiently.
Prefer status/answer only when the real history already supports task completion.
Return JSON only with exactly this shape:
{"selected_index": <integer>}
"""

POLICY_HISTORY_NUM_OBSERVATIONS = 5
WORLD_MODEL_HISTORY_NUM_OBSERVATIONS = 3
POLICY_DEFAULT_TEMPERATURE = 1.0
POLICY_DEFAULT_TOP_P = 0.95
WORLD_MODEL_DEFAULT_MAX_TOKENS = 3072
SELECTOR_OBSERVATION_MAX_CHARS = 10000
_world_model_system_prompt_cache: str | None = None

def compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def clip(value: Any, limit: int = 24000) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]..."


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "N/A"
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60)}s"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h{minutes}m"


def _run_epochs_via_subprocess(args: argparse.Namespace) -> int:
    epochs = max(1, int(args.epochs))
    base_root = Path(args.output_root).resolve()
    base_root.mkdir(parents=True, exist_ok=True)
    base_run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    script = os.path.abspath(sys.argv[0])

    skip_value_tokens = {"--epochs", "--rounds", "--output-root", "--run-id"}
    argv: list[str] = []
    skip_next = False
    for token in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if token in skip_value_tokens:
            skip_next = True
            continue
        if any(token.startswith(f"{name}=") for name in skip_value_tokens):
            continue
        argv.append(token)

    summary: list[dict[str, Any]] = []
    exit_code = 0
    for epoch in range(1, epochs + 1):
        epoch_root = base_root / f"epoch_{epoch:04d}"
        epoch_run_id = f"{base_run_id}-epoch-{epoch:04d}"
        cmd = [sys.executable, "-u", script] + argv + [
            "--epochs",
            "1",
            "--output-root",
            str(epoch_root),
            "--run-id",
            epoch_run_id,
        ]
        print(
            f"[epoch {epoch}/{epochs}] launching child: {epoch_run_id}",
            flush=True,
        )
        started = time.monotonic()
        rc = subprocess.call(cmd)
        elapsed = time.monotonic() - started
        print(
            f"[epoch {epoch}/{epochs}] finished rc={rc} elapsed={format_duration(elapsed)}",
            flush=True,
        )
        summary.append(
            {
                "epoch": epoch,
                "run_id": epoch_run_id,
                "output_root": str(epoch_root),
                "returncode": rc,
                "elapsed_sec": elapsed,
            }
        )
        if rc != 0:
            exit_code = rc

    summary_path = base_root / "epochs_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"epochs summary: {summary_path}", flush=True)
    return exit_code


def sanitize_observation(value: Any) -> Any:
    """Keep local trajectories a11y-only and avoid embedding screenshots."""
    if isinstance(value, list):
        return [sanitize_observation(item) for item in value]
    if not isinstance(value, dict):
        return value
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key in {
            "screenshot",
            "screenshot_base64",
            "image",
            "image_base64",
            "artifact_ref",
            "artifact_refs",
        }:
            continue
        result[key] = sanitize_observation(item)
    return result


def observation_value(payload: Any) -> dict[str, Any]:
    value = payload.get("observation") if isinstance(payload, dict) else None
    if value is None and isinstance(payload, dict):
        value = payload.get("current_observation")
    if value is None:
        value = payload
    if isinstance(value, dict) and isinstance(value.get("observation"), dict):
        value = value["observation"]
    return value if isinstance(value, dict) else {}


def normalize_ui_elements(observation: dict[str, Any]) -> list[dict[str, Any]]:
    content = observation.get("content") if isinstance(observation, dict) else {}
    if not isinstance(content, dict):
        content = {}
    elements = content.get("ui_elements")
    if not isinstance(elements, list):
        return []
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(elements):
        if not isinstance(item, dict):
            continue
        copy = dict(item)
        copy.setdefault("index", index)
        normalized.append(copy)
    return normalized


def _bounds_text(value: Any) -> str:
    if isinstance(value, dict):
        left = value.get("left", value.get("x_min", value.get("x1")))
        top = value.get("top", value.get("y_min", value.get("y1")))
        right = value.get("right", value.get("x_max", value.get("x2")))
        bottom = value.get("bottom", value.get("y_max", value.get("y2")))
        if all(isinstance(item, (int, float)) for item in (left, top, right, bottom)):
            return f"({int(left)},{int(top)})-({int(right)},{int(bottom)})"
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        left, top, right, bottom = value[:4]
        if all(isinstance(item, (int, float)) for item in (left, top, right, bottom)):
            return f"({int(left)},{int(top)})-({int(right)},{int(bottom)})"
    return ""


def _node_text(
    node: dict[str, Any],
    *,
    include_package: bool,
) -> str:
    parts: list[str] = []
    class_name = str(node.get("class_name") or "").strip()
    if class_name:
        parts.append(f"class={class_name}")
    text = node.get("text")
    if isinstance(text, str) and text:
        parts.append(f"text={text!r}")
    description = node.get("content_description")
    if isinstance(description, str) and description:
        parts.append(f"desc={description!r}")
    hint = node.get("hint_text")
    if isinstance(hint, str) and hint:
        parts.append(f"hint={hint!r}")
    flags: list[str] = []
    for key, label in (
        ("is_clickable", "clickable"),
        ("is_long_clickable", "long-clickable"),
        ("is_editable", "editable"),
        ("is_scrollable", "scrollable"),
        ("is_enabled", "enabled"),
        ("is_focused", "focused"),
    ):
        if node.get(key) is True:
            flags.append(label)
    if node.get("is_visible_to_user") is False:
        flags.append("hidden")
    if flags:
        parts.append("[" + " ".join(flags) + "]")
    resource_id = (
        node.get("view_id_resource_name")
        or node.get("resource_name")
        or node.get("resource_id")
    )
    if resource_id:
        parts.append(f"resource={resource_id}")
    if include_package:
        package_name = str(node.get("package_name") or "").strip()
        if package_name:
            parts.append(f"package={package_name}")
    bounds = _bounds_text(node.get("bounds_in_screen") or node.get("bounds"))
    if bounds:
        parts.append(f"bounds={bounds}")
    unique_id = node.get("unique_id")
    if unique_id is not None:
        parts.append(f"uid={unique_id}")
    return " ".join(part for part in parts if part)


def ui_elements_text(elements: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for fallback_index, element in enumerate(elements):
        index = element.get("index", fallback_index)
        rendered = _node_text(element, include_package=True)
        if not rendered:
            rendered = "empty"
        lines.append(f"[{index}] {rendered}")
    return "\n".join(lines) if lines else "No structured UI elements were returned."


def a11y_tree_text(a11y_tree: Any) -> str:
    if not isinstance(a11y_tree, dict):
        return ""
    windows = a11y_tree.get("windows")
    if not isinstance(windows, list):
        return ""
    lines: list[str] = []
    for window_index, window in enumerate(windows):
        if not isinstance(window, dict):
            continue
        tree = window.get("tree")
        if not isinstance(tree, dict):
            continue
        nodes = tree.get("nodes")
        if not isinstance(nodes, list):
            continue
        meta: list[str] = [f"W{window_index}"]
        for key, label in (
            ("window_type", "type"),
            ("id", "id"),
            ("is_active", "active"),
            ("is_focused", "focused"),
        ):
            value = window.get(key)
            if value is not None:
                meta.append(f"{label}={value}")
        bounds = _bounds_text(window.get("bounds_in_screen"))
        if bounds:
            meta.append(f"bounds={bounds}")
        lines.append(" ".join(meta))
        for node_index, node in enumerate(nodes):
            rendered = _node_text(node, include_package=False)
            if not rendered:
                rendered = "empty"
            lines.append(f"  [{node_index}] {rendered}")
    return "\n".join(lines)


def android_observation_text(
    observation: dict[str, Any],
    *,
    goal: str,
    include_full_tree: bool = True,
) -> str:
    content = observation.get("content") if isinstance(observation, dict) else {}
    if not isinstance(content, dict):
        content = {}
    runtime_goal = str(content.get("goal") or goal or "")
    app_name = str(content.get("app_name") or "")
    activity = str(content.get("foreground_activity") or "")
    elements = normalize_ui_elements(observation)

    parts = [f"Goal: {runtime_goal}"]
    if app_name:
        parts.append(f"App: {app_name}")
    if activity:
        parts.append(f"Foreground activity: {activity}")
    if elements:
        parts.append("UI elements:\n" + ui_elements_text(elements))
    if include_full_tree or not elements:
        a11y_tree = content.get("a11y_tree")
        if a11y_tree is not None:
            tree_text = a11y_tree_text(a11y_tree)
            parts.append(
                "Accessibility tree:\n" + tree_text
                if tree_text
                else "Accessibility tree: none"
            )
    return "\n".join(parts)


def observation_to_natural_language_block(
    observation: dict[str, Any],
    goal: str,
) -> str:
    return "###[Observation]\n" + android_observation_text(
        observation,
        goal=goal,
        include_full_tree=True,
    )


def compact_observation(observation: Any) -> dict[str, Any]:
    if not isinstance(observation, dict):
        observation = {}
    return {
        "record_type": "observation",
        "generation": observation.get("generation"),
        "step": observation.get("step"),
        "kind": observation.get("kind", "android.accessibility_tree"),
        "observation_id": observation.get("observation_id"),
        "observation": sanitize_observation(observation),
    }


def extract_json_object(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    candidates = [text]
    candidates.extend(
        re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.I | re.S)
    )
    action_match = re.search(r"Action:\s*(\{.*\})", text, flags=re.I | re.S)
    if action_match:
        candidates.append(action_match.group(1))

    for candidate in candidates:
        try:
            value = json.loads(candidate.strip())
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
            if isinstance(value, dict) and "action_type" in value:
                return value
        except json.JSONDecodeError:
            pass
    raise ValueError("model response does not contain a valid action JSON")


def parse_reason_action(text: str) -> tuple[str, dict[str, Any]]:
    reason_match = re.search(
        r"Reason:\s*(.*?)\s*Action:",
        text or "",
        flags=re.I | re.S,
    )
    reason = reason_match.group(1).strip() if reason_match else ""
    return reason, extract_json_object(text or "")


def _is_coordinate_pair(value: Any) -> bool:
    if isinstance(value, dict):
        return all(isinstance(value.get(key), (int, float)) for key in ("x", "y"))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return all(isinstance(item, (int, float)) for item in value)
    return False


def _validate_optional_index(
    action: dict[str, Any],
    element_count: int,
) -> None:
    index = action.get("index")
    if index is None:
        return
    if not isinstance(index, int):
        raise ValueError("index must be an integer")
    if index < 0 or index >= element_count:
        raise ValueError(
            f"index {index} is outside current UI element range 0..{element_count - 1}"
        )


def validate_action(action: dict[str, Any], element_count: int) -> None:
    action_type = action.get("action_type")
    if action_type not in ALLOWED_ACTION_TYPES:
        raise ValueError(f"unsupported action_type: {action_type!r}")
    if action_type == "status" and action.get("goal_status") not in {
        "complete",
        "infeasible",
    }:
        raise ValueError("status requires goal_status complete or infeasible")
    if action_type == "answer" and not isinstance(action.get("text"), str):
        raise ValueError("answer requires string text")
    if action_type == "input_text" and not isinstance(action.get("text"), str):
        raise ValueError("input_text requires string text")
    if action_type == "open_app" and not isinstance(action.get("app_name"), str):
        raise ValueError("open_app requires string app_name")
    if action_type in {"click", "double_tap", "long_press"}:
        has_index = action.get("index") is not None
        has_xy = all(
            isinstance(action.get(key), (int, float)) for key in ("x", "y")
        )
        if not has_index and not has_xy:
            raise ValueError(f"{action_type} requires index or x/y")
        if has_index:
            _validate_optional_index(action, element_count)
        if action_type == "long_press" and "press_duration" in action:
            if not isinstance(action.get("press_duration"), (int, float)):
                raise ValueError("long_press press_duration must be numeric")
    if action_type in {"scroll", "swipe"}:
        if action.get("direction") not in {"up", "down", "left", "right"}:
            raise ValueError(f"{action_type} requires direction up|down|left|right")
        _validate_optional_index(action, element_count)
        percent_key = "scroll_percent" if action_type == "scroll" else "swipe_percent"
        if percent_key in action:
            percent = action.get(percent_key)
            if not isinstance(percent, (int, float)) or not 0 <= float(percent) <= 1:
                raise ValueError(f"{percent_key} must be a number between 0 and 1")
    if action_type == "drag_and_drop":
        for key in ("start_position", "end_position"):
            if not _is_coordinate_pair(action.get(key)):
                raise ValueError(
                    f"drag_and_drop requires {key} as {{x, y}} or [x, y]"
                )
        if "press_duration" in action and not isinstance(
            action.get("press_duration"), (int, float)
        ):
            raise ValueError("drag_and_drop press_duration must be numeric")


def bounds_center(element: dict[str, Any]) -> tuple[int, int] | None:
    for key in ("bounds", "bbox", "bbox_pixels"):
        value = element.get(key)
        if isinstance(value, dict):
            left = value.get("left", value.get("x", value.get("x1")))
            top = value.get("top", value.get("y", value.get("y1")))
            right = value.get("right", value.get("x2"))
            bottom = value.get("bottom", value.get("y2"))
            if all(isinstance(v, (int, float)) for v in (left, top, right, bottom)):
                return (
                    (int(left) + int(right)) // 2,
                    (int(top) + int(bottom)) // 2,
                )
        if isinstance(value, (list, tuple)) and len(value) >= 4:
            left, top, right, bottom = value[:4]
            if all(isinstance(v, (int, float)) for v in (left, top, right, bottom)):
                return (
                    (int(left) + int(right)) // 2,
                    (int(top) + int(bottom)) // 2,
                )
    return None


def element_center(
    elements: list[dict[str, Any]],
    index: int,
) -> tuple[int, int] | None:
    for element in elements:
        if element.get("index") == index:
            return bounds_center(element)
    return None


def _action_call_from_runtime(
    action: dict[str, Any],
    elements: list[dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    action_type = action.get("action_type")
    if action_type == "status":
        return "status", {"goal_status": action.get("goal_status")}
    if action_type == "answer":
        return "answer", {"text": action.get("text", "")}
    if action_type == "open_app":
        return "open_app", {"app_name": action.get("app_name", "")}
    if action_type == "wait":
        return "wait", {}
    if action_type == "navigate_back":
        return "navigate_back", {}
    if action_type == "navigate_home":
        return "navigate_home", {}
    if action_type == "scroll":
        args = {"direction": action.get("direction", "down")}
        if action.get("index") is not None:
            args["index"] = int(action["index"])
        if "scroll_percent" in action:
            args["scroll_percent"] = action["scroll_percent"]
        return "scroll", args
    if action_type == "swipe":
        direction = action.get("direction")
        if direction in {"up", "down", "left", "right"}:
            args = {"direction": direction}
            if action.get("index") is not None:
                args["index"] = int(action["index"])
            if "swipe_percent" in action:
                args["swipe_percent"] = action["swipe_percent"]
            return "swipe", args
        return None
    if action_type == "input_text":
        args = {"text": action.get("text", "")}
        if action.get("index") is not None:
            args["index"] = int(action["index"])
        if "clear_text" in action:
            args["clear_text"] = action["clear_text"]
        return "input_text", args
    if action_type == "keyboard_enter":
        return "keyboard_enter", {}
    if action_type in {"click", "double_tap", "long_press"}:
        target_name = action_type
        index = action.get("index")
        if index is not None:
            args = {"index": int(index)}
            center = element_center(elements or [], int(index))
            if center is not None:
                args["x"] = center[0]
                args["y"] = center[1]
            if action_type == "long_press" and "press_duration" in action:
                args["press_duration"] = action["press_duration"]
            return target_name, args
        if all(isinstance(action.get(key), (int, float)) for key in ("x", "y")):
            args = {
                "x": int(action["x"]),
                "y": int(action["y"]),
            }
            if action_type == "long_press" and "press_duration" in action:
                args["press_duration"] = action["press_duration"]
            return target_name, args
        return None
    if action_type == "drag_and_drop":
        args = {
            key: action[key]
            for key in ("start_position", "end_position", "press_duration")
            if key in action
        }
        return "drag_drop", args
    if action_type == "unknown":
        return "unknown", {}
    return None


def action_to_natural_language_block(
    action: dict[str, Any],
    elements: list[dict[str, Any]],
) -> str:
    parsed = _action_call_from_runtime(action, elements)
    if parsed is None:
        return (
            "###[Action]\nUse unsupported AndroidWorld action exactly as recorded: "
            + json.dumps(action, ensure_ascii=False)
        )
    name, args = parsed
    call_text = android_pipeline.format_call(name, args)
    natural = android_pipeline.action_to_natural_language(
        call_text, ANDROID_WORLD_MODEL_CONFIG
    )
    return "###[Action]\n" + natural


def actions_to_natural_language_block(
    actions: list[dict[str, Any]],
    elements: list[dict[str, Any]],
) -> str:
    """Convert a sequential Android action batch to one NL action block."""
    bodies: list[str] = []
    for action in actions:
        block = action_to_natural_language_block(action, elements)
        if block.startswith("###[Action]\n"):
            block = block[len("###[Action]\n") :]
        bodies.append(block)
    return "###[Action]\n" + "\n\n".join(bodies)


def action_save_metadata(
    action: dict[str, Any],
    reason: str,
    elements: list[dict[str, Any]],
) -> dict[str, Any]:
    parsed = _action_call_from_runtime(action, elements)
    return {
        "raw_action": action,
        "reason": reason,
        "action_type": action.get("action_type"),
        "parsed_action": list(parsed) if parsed else None,
        "action_call": (
            android_pipeline.format_call(*parsed) if parsed else None
        ),
        "natural_language_action": action_to_natural_language_block(action, elements),
    }


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: float,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
    }
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if parallel_tool_calls is not None:
        body["parallel_tool_calls"] = parallel_tool_calls

    last_error: str | None = None
    for attempt in range(3):
        started = time.monotonic()
        try:
            response = requests.post(
                base_url.rstrip("/") + "/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "api-key": api_key,
                },
                json=body,
                timeout=timeout,
                proxies=REQUESTS_PROXIES,
            )
            elapsed = time.monotonic() - started
            if os.environ.get("WORLD_MODEL_TIMING"):
                print(
                    f"[timing] chat model={model} base={base_url} "
                    f"attempt={attempt} status={response.status_code} "
                    f"elapsed={elapsed:.2f}s",
                    flush=True,
                )
            if response.status_code >= 300:
                last_error = f"HTTP {response.status_code}: {response.text[:500]}"
            else:
                return response.json()
        except requests.RequestException as exc:
            elapsed = time.monotonic() - started
            if os.environ.get("WORLD_MODEL_TIMING"):
                print(
                    f"[timing] chat model={model} base={base_url} "
                    f"attempt={attempt} error={type(exc).__name__} "
                    f"elapsed={elapsed:.2f}s",
                    flush=True,
                )
            last_error = repr(exc)
        if attempt < 2:
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"chat completion failed: {last_error}")


def load_api_key(key_file: Path, key_index: int) -> str:
    key = (
        DEFAULT_API_KEY
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("TESTTIME_API_KEY")
    )
    if key:
        return key
    if not key_file.exists():
        raise SystemExit(f"key file not found: {key_file}")
    lines = [
        line.strip()
        for line in key_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if key_index < 1 or key_index > len(lines):
        raise SystemExit(
            f"key file has {len(lines)} non-empty lines; requested key index {key_index}"
        )
    return lines[key_index - 1]

def build_android_world_model_system_prompt() -> str:
    global _world_model_system_prompt_cache
    if _world_model_system_prompt_cache is not None:
        return _world_model_system_prompt_cache
    tool_calls = [
        android_pipeline.format_call("click", {"x": 0, "y": 0}),
        android_pipeline.format_call("double_tap", {"x": 0, "y": 0}),
        android_pipeline.format_call("long_press", {"x": 0, "y": 0}),
        android_pipeline.format_call("input_text", {"text": "hello"}),
        android_pipeline.format_call("keyboard_enter", {}),
        android_pipeline.format_call("navigate_back", {}),
        android_pipeline.format_call("navigate_home", {}),
        android_pipeline.format_call("scroll", {"direction": "down"}),
        android_pipeline.format_call("swipe", {"direction": "up"}),
        android_pipeline.format_call("open_app", {"app_name": "Settings"}),
        android_pipeline.format_call(
            "drag_drop",
            {"start_position": {"x": 0, "y": 0}, "end_position": {"x": 0, "y": 0}},
        ),
        android_pipeline.format_call("wait", {}),
        android_pipeline.format_call("answer", {"text": "final answer"}),
        android_pipeline.format_call("status", {"goal_status": "complete"}),
        android_pipeline.format_call("unknown", {}),
    ]
    fake_messages = [
        {
            "role": "user",
            "content": "###[Action]\n" + "\n".join(tool_calls),
        }
    ]
    prompt = android_pipeline.build_system_prompt(
        ANDROID_WORLD_MODEL_CONFIG,
        fake_messages,
        "android_world-world-model",
    )
    _world_model_system_prompt_cache = prompt
    return prompt


def _history_sequence(
    history: list[tuple[str | None, str]],
) -> list[str]:
    sequence: list[str] = []
    for action_block, observation_block in history:
        if action_block is None:
            sequence.append(observation_block)
        else:
            sequence.extend([action_block, observation_block])
    return sequence


def build_world_model_prompt(
    goal: str,
    history: list[tuple[str | None, str]],
    action_block: str,
) -> str:
    prefix = f"###[Goal]\n{goal}" if goal else ""
    history_blocks = _history_sequence(history)[
        -(WORLD_MODEL_HISTORY_NUM_OBSERVATIONS * 2 - 1) :
    ]
    parts = [prefix] if prefix else []
    parts.extend(history_blocks)
    parts.append(action_block)
    return "\n\n".join(part for part in parts if part)


def world_model_predict(
    *,
    goal: str,
    history: list[tuple[str | None, str]],
    action_block: str,
    base_urls: str,
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: float,
) -> str:
    prompt = build_world_model_prompt(goal, history, action_block)
    system = build_android_world_model_system_prompt()
    urls = [
        item.strip()
        for item in re.split(r"[\s,]+", base_urls or "")
        if item.strip()
    ]
    if not urls:
        raise RuntimeError("world model base URLs are empty")
    last_error: str | None = None
    for base_url in urls:
        try:
            response = chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            choices = response.get("choices") or []
            if not choices:
                raise RuntimeError("world model returned no choices")
            message = choices[0].get("message") or {}
            raw = str(message.get("content") or "").strip()
            if "###[Observation]" in raw:
                raw = raw.split("###[Observation]", 1)[1].strip()
            return raw
        except Exception as exc:
            last_error = repr(exc)
    raise RuntimeError(f"world model prediction failed: {last_error}")


def selector_context_text(
    goal: str,
    history: list[tuple[str | None, str]],
) -> str:
    lines = [f"###[Goal]\n{goal or '(none)'}"]
    history_blocks = _history_sequence(history)[
        -(WORLD_MODEL_HISTORY_NUM_OBSERVATIONS * 2 - 1) :
    ]
    if history_blocks:
        lines.append("###[History]")
        lines.extend(history_blocks)
    return "\n\n".join(lines)


def parse_selected_index(raw: str) -> int:
    raw = (raw or "").strip()
    if not raw:
        return 0
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            for key in ("selected_index", "index", "choice", "selected"):
                if key in data:
                    return int(data[key])
            return 0
        if isinstance(data, int):
            return data
        return 0
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    match = re.search(
        r'["\']?(?:selected_index|index|choice)["\']?\s*[:=]\s*(\d+)',
        raw,
        re.IGNORECASE,
    )
    if match:
        return int(match.group(1))
    numbers = re.findall(r"\b(\d+)\b", raw)
    return int(numbers[0]) if numbers else 0


def select_world_model_candidate(
    *,
    goal: str,
    history: list[tuple[str | None, str]],
    candidates: list[dict[str, Any]],
    api_base_url: str,
    api_key: str,
    model: str,
    timeout: float,
) -> int:
    lines = [selector_context_text(goal, history), "## Candidate Actions"]
    for index, candidate in enumerate(candidates):
        actions = candidate.get("actions") or [candidate.get("action") or {}]
        lines.append(
            f"{index}. Actions: "
            + " ; ".join(compact_json(a) for a in actions if a is not None)
        )
        prediction = clip(
            candidate.get("prediction") or "(no prediction)",
            SELECTOR_OBSERVATION_MAX_CHARS,
        )
        lines.append(f"Predicted Observation:\n{prediction}")
    lines.append(
        "Choose the single most promising candidate. "
        'Return only this JSON object: {"selected_index": <integer>}.'
    )
    response = chat_completion(
        base_url=api_base_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(lines)},
        ],
        temperature=0.0,
        top_p=1.0,
        max_tokens=128,
        timeout=timeout,
    )
    choices = response.get("choices") or []
    raw = ""
    if choices:
        raw = str((choices[0].get("message") or {}).get("content") or "")
    selected = parse_selected_index(raw)
    if 0 <= selected < len(candidates):
        return selected
    return 0


class RuntimeClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def get_health(self) -> dict[str, Any]:
        response = self.request("GET", "/health/ready", timeout=20)
        if response.status_code >= 300:
            raise RuntimeError(
                f"GET health/ready failed: HTTP {response.status_code}: "
                f"{response.text[:1000]}"
            )
        return response.json()

    def request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        return requests.request(
            method,
            self.base_url + path,
            timeout=kwargs.pop("timeout", 120),
            proxies=REQUESTS_PROXIES,
            **kwargs,
        )

    def get_tasks(
        self,
        environment_id: str = DEFAULT_ENVIRONMENT_ID,
    ) -> list[dict[str, Any]]:
        response = self.request(
            "GET",
            f"/v1/environments/{environment_id}/tasks",
            timeout=120,
        )
        if response.status_code >= 300:
            raise RuntimeError(
                f"GET tasks failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        payload = response.json()
        tasks = payload.get("tasks", []) if isinstance(payload, dict) else payload
        return [
            item
            for item in tasks
            if isinstance(item, dict) and item.get("task_id")
        ]

    def create_episode(
        self,
        task_id: str,
        rollout_id: str,
        environment_id: str = DEFAULT_ENVIRONMENT_ID,
    ) -> dict[str, Any]:
        body = {
            "environment_id": environment_id,
            "task_id": task_id,
            "rollout_id": rollout_id,
        }
        delay = 1.0
        last_error: str | None = None
        for attempt in range(8):
            try:
                response = self.request(
                    "POST",
                    "/v1/episodes",
                    timeout=240,
                    headers={
                        "Content-Type": "application/json",
                        "Idempotency-Key": f"{rollout_id}-create",
                    },
                    json=body,
                )
                if response.status_code in (200, 201):
                    return response.json()
                last_error = f"HTTP {response.status_code}: {response.text[:1000]}"
                if response.status_code == 429:
                    retry_after = 1.0
                    try:
                        details = (response.json().get("error") or {})
                        raw_ms = details.get("retry_after_ms")
                        if isinstance(raw_ms, (int, float)):
                            retry_after = max(0.1, float(raw_ms) / 1000.0)
                    except Exception:
                        pass
                    time.sleep(min(max(delay, retry_after), 30.0))
                    delay = min(delay * 2.0, 30.0)
                    continue
                raise RuntimeError(f"POST episodes failed: {last_error}")
            except requests.RequestException as exc:
                last_error = repr(exc)
                if attempt < 7:
                    time.sleep(min(delay, 30.0))
                    delay = min(delay * 2.0, 30.0)
                    continue
        raise RuntimeError(f"POST episodes failed after retries: {last_error}")

    def get_episode(self, episode_id: str) -> dict[str, Any]:
        response = self.request("GET", f"/v1/episodes/{episode_id}", timeout=120)
        if response.status_code >= 300:
            raise RuntimeError(
                f"GET episode failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        return response.json()

    def wait_until_ready(
        self,
        episode: dict[str, Any],
        timeout_sec: int = 1200,
    ) -> dict[str, Any]:
        state = str(episode.get("state", "")).upper()
        if state == "READY":
            return episode
        episode_id = str(episode["episode_id"])
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            episode = self.get_episode(episode_id)
            state = str(episode.get("state", "")).upper()
            if state == "READY":
                return episode
            if state not in {"CREATING", "PROVISIONING", "PENDING"}:
                raise RuntimeError(
                    f"episode {episode_id} entered unexpected state {state or 'UNKNOWN'}"
                )
            time.sleep(2)
        raise RuntimeError(
            f"episode {episode_id} did not become READY within {timeout_sec}s "
            f"(last state: {state or 'UNKNOWN'})"
        )

    def get_observation(self, episode_id: str) -> dict[str, Any]:
        response = self.request(
            "GET", f"/v1/episodes/{episode_id}/observation", timeout=120
        )
        if response.status_code >= 300:
            raise RuntimeError(
                f"GET observation failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        return response.json()

    def act(
        self,
        episode_id: str,
        action: dict[str, Any],
        generation: int,
        step: int,
    ) -> dict[str, Any]:
        response = self.request(
            "POST",
            f"/v1/episodes/{episode_id}/actions",
            timeout=120,
            headers={"Content-Type": "application/json"},
            json={
                "action_id": f"tt-{episode_id}-{uuid.uuid4().hex}",
                "action_type": "android_world.action.v1",
                "schema_version": "1",
                "expected_generation": generation,
                "expected_step": step,
                "payload": {"action": action},
            },
        )
        if response.status_code >= 300:
            raise RuntimeError(
                f"POST action failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        return response.json()

    def finalize(self, episode_id: str) -> dict[str, Any]:
        response = self.request(
            "POST",
            f"/v1/episodes/{episode_id}/finalize",
            timeout=120,
            headers={"Content-Type": "application/json"},
            json={},
        )
        if response.status_code >= 300:
            raise RuntimeError(
                f"POST finalize failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        return response.json()

    def result(self, episode_id: str) -> dict[str, Any]:
        response = self.request(
            "GET", f"/v1/episodes/{episode_id}/result", timeout=120
        )
        if response.status_code >= 300:
            raise RuntimeError(
                f"GET result failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        return response.json()

    def destroy(self, episode_id: str) -> dict[str, Any]:
        response = self.request(
            "POST",
            f"/v1/episodes/{episode_id}/destroy",
            timeout=30,
            headers={"Content-Type": "application/json"},
            json={},
        )
        if response.status_code >= 300:
            raise RuntimeError(
                f"POST destroy failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        return response.json()


def register_active_episode(episode_id: str) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_EPISODES.add(episode_id)


def unregister_active_episode(episode_id: str) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_EPISODES.discard(episode_id)


def destroy_active_episodes(runtime: RuntimeClient) -> None:
    with _ACTIVE_LOCK:
        episode_ids = list(_ACTIVE_EPISODES)
    for episode_id in episode_ids:
        try:
            runtime.destroy(episode_id)
        except Exception:
            pass
        finally:
            unregister_active_episode(episode_id)


def handle_stop_signal(signum: int, _frame: Any) -> None:
    _STOP_EVENT.set()


def wait_for_android_world_warm_pool(
    runtime: RuntimeClient,
    *,
    required: int,
    timeout_sec: int,
    poll_interval: float = 10.0,
) -> None:
    """Wait until the pinned worker has enough idle AndroidWorld warm runtimes.

    The worker reuses a fixed warm pool.  If a previous process exited without
    destroying episodes, ``idle`` can be temporarily zero; in that case we wait
    for worker recovery instead of creating a storm of CAPACITY_EXHAUSTED
    episodes.
    """

    if timeout_sec <= 0:
        return
    deadline = time.monotonic() + timeout_sec
    last_status = ""
    while time.monotonic() < deadline:
        if _STOP_EVENT.is_set():
            raise KeyboardInterrupt("sampler stopping")
        try:
            health = runtime.get_health()
            provider = (
                (health.get("providers") or {})
                .get(DEFAULT_ENVIRONMENT_ID, {})
            )
            idle = int(provider.get("idle") or 0)
            leased = int(provider.get("leased") or 0)
            available = int(provider.get("available") or 0)
            configured = int(provider.get("configured_size") or 0)
        except Exception as exc:
            print(f"warm pool check failed: {exc!r}", flush=True)
            time.sleep(poll_interval)
            continue

        last_status = (
            f"android_world warm pool idle={idle} leased={leased} "
            f"available={available} configured={configured}"
        )
        if available >= required:
            print(
                f"warm pool ready: {last_status}; required={required}",
                flush=True,
            )
            return
        print(
            f"waiting for AndroidWorld warm pool: {last_status}; "
            f"required={required}",
            flush=True,
        )
        time.sleep(poll_interval)

    raise RuntimeError(
        f"timed out waiting for AndroidWorld warm pool; required={required}; "
        f"last_status={last_status or 'unknown'}"
    )

def tool_call_to_android_action(
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    name = (name or "").strip().lower()
    if name in {"android_action", "android_world_action"}:
        action = arguments.get("action")
        if isinstance(action, dict):
            return action
        if isinstance(arguments, dict) and "action_type" in arguments:
            return arguments
        raise RuntimeError(
            f"{name} requires an 'action' object, got {arguments!r}"
        )

    action: dict[str, Any] = {"action_type": name}
    if name == "status":
        action["goal_status"] = arguments.get("goal_status")
        return action
    if name == "answer":
        action["text"] = arguments.get("text", "")
        return action
    if name in {"click", "double_tap", "long_press"}:
        if arguments.get("index") is not None:
            action["index"] = int(arguments["index"])
        if "x" in arguments and "y" in arguments:
            action["x"] = arguments["x"]
            action["y"] = arguments["y"]
        if name == "long_press" and "press_duration" in arguments:
            action["press_duration"] = arguments["press_duration"]
        return action
    if name == "input_text":
        action["text"] = arguments["text"]
        if arguments.get("index") is not None:
            action["index"] = int(arguments["index"])
        if "clear_text" in arguments:
            action["clear_text"] = arguments["clear_text"]
        return action
    if name in {"navigate_back", "navigate_home", "wait", "keyboard_enter", "unknown"}:
        return action
    if name in {"scroll", "swipe"}:
        action["direction"] = arguments.get("direction", "down")
        if arguments.get("index") is not None:
            action["index"] = int(arguments["index"])
        percent_key = "scroll_percent" if name == "scroll" else "swipe_percent"
        if percent_key in arguments:
            action[percent_key] = arguments[percent_key]
        return action
    if name == "open_app":
        action["app_name"] = arguments.get("app_name", "")
        return action
    if name == "drag_and_drop":
        for key in ("start_position", "end_position", "press_duration"):
            if key in arguments:
                action[key] = arguments[key]
        return action
    raise RuntimeError(f"unsupported tool call: {name}({arguments!r})")


def sample_policy_actions(
    messages: list[dict[str, str]],
    args: argparse.Namespace,
    api_key: str,
) -> list[dict[str, Any]]:
    if getattr(args, "policy_tool_calls", False):
        response = chat_completion(
            base_url=args.api_base_url,
            api_key=api_key,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_response_tokens,
            timeout=args.llm_timeout,
            tools=ANDROID_ACTION_TOOLS,
            tool_choice="required",
            parallel_tool_calls=True,
        )
        choices = response.get("choices") or []
        if not choices:
            raise RuntimeError("LLM returned no choices")
        message = choices[0].get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            samples: list[dict[str, Any]] = []
            reason = str(
                message.get("content")
                or message.get("reasoning_content")
                or message.get("reasoning")
                or ""
            ).strip()
            for tool_call in tool_calls:
                function = tool_call.get("function") or {}
                name = str(function.get("name") or "")
                raw_arguments = str(function.get("arguments") or "{}")
                try:
                    arguments = json.loads(raw_arguments or "{}")
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"invalid tool-call arguments: {raw_arguments!r}"
                    ) from exc
                if not isinstance(arguments, dict):
                    raise RuntimeError(
                        f"tool-call arguments must be an object: {raw_arguments!r}"
                    )
                action = tool_call_to_android_action(name, arguments)
                samples.append(
                    {
                        "reason": reason,
                        "action": action,
                        "policy_tool_call": {
                            "name": name,
                            "arguments": arguments,
                            "arguments_json": raw_arguments,
                        },
                    }
                )
            if samples:
                return samples

    response = chat_completion(
        base_url=args.api_base_url,
        api_key=api_key,
        model=args.model,
        messages=messages,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_response_tokens,
        timeout=args.llm_timeout,
    )
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError("LLM returned no choices")
    message = choices[0].get("message") or {}
    raw_content = str(message.get("content") or "")
    reasoning = str(
        message.get("reasoning_content") or message.get("reasoning") or ""
    )
    try:
        reason, action = parse_reason_action(raw_content)
    except ValueError:
        if reasoning:
            reason, action = parse_reason_action(reasoning)
        else:
            raise
    return [{"reason": reason, "action": action, "policy_tool_call": None}]


def sample_world_model_turn(
    *,
    goal: str,
    messages: list[dict[str, str]],
    history: list[tuple[str | None, str]],
    elements: list[dict[str, Any]],
    args: argparse.Namespace,
    api_key: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _ in range(max(1, int(args.policy_samples))):
        samples = sample_policy_actions(messages, args, api_key)
        actions = [dict(sample.get("action") or {}) for sample in samples]
        for action in actions:
            validate_action(action, len(elements))
        batch_key = json.dumps(actions, ensure_ascii=False, sort_keys=True)
        if batch_key in seen:
            continue
        seen.add(batch_key)
        reasons = [str(sample.get("reason") or "") for sample in samples]
        policy_tool_calls = [
            sample.get("policy_tool_call") for sample in samples
        ]
        is_final_batch = any(
            action.get("action_type") in {"status", "answer"} for action in actions
        )
        if is_final_batch:
            prediction = "Episode final action batch: " + compact_json(actions) + "."
            candidate = {
                "kind": "final",
                "actions": actions,
                "action": compact_json(actions),
                "prediction": prediction,
                "reasons": reasons,
                "policy_tool_calls": policy_tool_calls,
            }
        else:
            action_block = actions_to_natural_language_block(actions, elements)
            prediction = world_model_predict(
                goal=goal,
                history=history,
                action_block=action_block,
                base_urls=args.world_model_base_urls,
                model=args.world_model_model,
                api_key=api_key,
                max_tokens=args.world_model_max_tokens,
                temperature=args.world_model_temperature,
                top_p=args.world_model_top_p,
                timeout=args.llm_timeout,
            )
            candidate = {
                "kind": "tool",
                "actions": actions,
                "action": compact_json(actions),
                "prediction": prediction,
                "reasons": reasons,
                "policy_tool_calls": policy_tool_calls,
            }
        candidates.append(candidate)

    if not candidates:
        raise RuntimeError("world-model policy produced no parseable candidates")

    selected_index = select_world_model_candidate(
        goal=goal,
        history=history,
        candidates=candidates,
        api_base_url=args.api_base_url,
        api_key=api_key,
        model=args.model,
        timeout=args.llm_timeout,
    )
    return candidates[selected_index], candidates, selected_index

def run_episode(
    *,
    runtime: RuntimeClient,
    task: dict[str, Any],
    args: argparse.Namespace,
    api_key: str,
    output_root: Path,
    run_id: str,
) -> dict[str, Any]:
    task_id = str(task["task_id"])
    task_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) or "item"
    instruction = str(task.get("instruction") or "")
    rollout_id = f"testtime-{run_id}-{task_slug}-{uuid.uuid4().hex[:8]}"
    episode_id: str | None = None
    generation = 1
    step = 0
    trajectory: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    actions_parsed: list[Any] = []
    actions_natural_language: list[str] = []
    policy_samples = 0
    world_model_calls = 0
    world_history: list[tuple[str | None, str]] = []
    world_model_turns: list[dict[str, Any]] = []
    messages: list[dict[str, str]] = []
    saved_messages: list[dict[str, Any]] = []
    status = "failed"
    error: str | None = None
    result_payload: dict[str, Any] = {}
    cleanup: dict[str, Any] = {}
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    limits = task.get("limits") if isinstance(task.get("limits"), dict) else {}
    max_actions = min(
        int(args.max_actions),
        int(float(limits.get("max_actions", args.max_actions))),
    )

    try:
        created = runtime.create_episode(task_id, rollout_id)
        episode_id = str(created["episode_id"])
        register_active_episode(episode_id)
        created = runtime.wait_until_ready(
            created, timeout_sec=args.episode_ready_timeout
        )
        initial_observation = observation_value(created.get("current_observation"))
        if not initial_observation:
            initial_observation = observation_value(runtime.get_observation(episode_id))
        generation = int(created.get("generation", 1))
        step = int(created.get("current_step", 0))
        observation = initial_observation

        if args.mode == "world_model":
            world_history.append(
                (None, observation_to_natural_language_block(observation, instruction))
            )

        messages = [
            {"role": "system", "content": ANDROID_SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {instruction}"},
        ]
        saved_messages = [
            {"role": "system", "content": ANDROID_SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {instruction}"},
        ]

        def _append_message(
            role: str,
            content: str,
            action_meta: dict[str, Any] | None = None,
        ) -> None:
            message: dict[str, Any] = {"role": role, "content": content}
            if role == "assistant" and action_meta is not None:
                message["tool_parsed_action"] = action_meta.get("parsed_action")
                message["action_call"] = action_meta.get("action_call")
                message["natural_language_action"] = action_meta.get(
                    "natural_language_action"
                )
            messages.append({"role": role, "content": content})
            saved_messages.append(message)
            max_turns = max(
                1,
                int(
                    getattr(args, "context_turns", None)
                    or POLICY_HISTORY_NUM_OBSERVATIONS
                ),
            )
            if len(messages) <= 2 + max_turns * 2:
                return
            messages[:] = messages[:2] + messages[-(max_turns * 2) :]

        def _sample_policy_with_tool_error_feedback(
            max_retries: int = 3,
        ) -> list[dict[str, Any]]:
            for _ in range(max(1, int(max_retries))):
                try:
                    return sample_policy_actions(messages, args, api_key)
                except Exception as exc:
                    _append_message(
                        "user",
                        "Tool error: the previous policy call did not produce a valid "
                        f"Android action. Error: {exc!r}\n"
                        "Return a valid action JSON based on the current UI elements.",
                    )
            return []

        initial_text = android_observation_text(
            observation,
            goal=instruction,
            include_full_tree=True,
        )
        _append_message(
            "user",
            "\n\nCurrent Android observation:\n"
            + clip(initial_text, args.max_obs_chars),
        )

        for turn in range(max_actions):
            elements = normalize_ui_elements(observation)
            selected: dict[str, Any] = {}
            turn_candidates: list[dict[str, Any]] = []
            selected_index = 0
            batch_samples: list[dict[str, Any]] = []

            if args.mode == "world_model":
                try:
                    selected, turn_candidates, selected_index = sample_world_model_turn(
                        goal=instruction,
                        messages=messages,
                        history=world_history,
                        elements=elements,
                        args=args,
                        api_key=api_key,
                    )
                except Exception:
                    batch_samples = _sample_policy_with_tool_error_feedback()
                    selected = {
                        "kind": "tool",
                        "actions": [s.get("action") for s in batch_samples],
                        "action": " ; ".join(
                            compact_json(s.get("action")) for s in batch_samples
                        ),
                        "prediction": None,
                        "reasons": [s.get("reason") or "" for s in batch_samples],
                        "policy_tool_calls": [
                            s.get("policy_tool_call") for s in batch_samples
                        ],
                    }
                    turn_candidates = [selected]
                    selected_index = 0
                batch_samples = []
                for action, reason, tool_call in zip(
                    selected.get("actions") or [],
                    selected.get("reasons") or [],
                    selected.get("policy_tool_calls") or [],
                ):
                    batch_samples.append(
                        {
                            "reason": reason,
                            "action": action,
                            "policy_tool_call": tool_call,
                        }
                    )
                policy_samples += len(turn_candidates)
                world_model_calls += sum(
                    1
                    for candidate in turn_candidates
                    if candidate.get("prediction") is not None
                )
                world_model_turns.append(
                    {
                        "turn": turn + 1,
                        "selected_id": selected_index,
                        "candidates": [
                            {
                                "id": candidate_index,
                                "kind": candidate.get("kind"),
                                "actions": candidate.get("actions"),
                                "predicted_observation": candidate.get("prediction"),
                            }
                            for candidate_index, candidate in enumerate(turn_candidates)
                        ],
                    }
                )
            else:
                batch_samples = _sample_policy_with_tool_error_feedback()
                policy_samples += len(batch_samples)

            if not batch_samples:
                _append_message(
                    "user",
                    "Tool error: no valid Android action was produced after retries. "
                    "Continue from the current UI elements, or use status/answer if "
                    "the task is already solved.",
                )
                continue

            stop_hit = False
            batch_failed = False
            for sample_index, sample in enumerate(batch_samples):
                action = sample.get("action") or {}
                reason = str(sample.get("reason") or "")
                current_elements = normalize_ui_elements(observation)
                try:
                    validate_action(action, len(current_elements))
                except Exception as exc:
                    _append_message(
                        "user",
                        f"Tool error: invalid Android action {compact_json(action)}: {exc!r}",
                    )
                    batch_failed = True
                    break

                action_meta = action_save_metadata(action, reason, current_elements)
                actions.append(action)
                actions_parsed.append(action_meta.get("parsed_action"))
                actions_natural_language.append(
                    action_meta.get("natural_language_action") or ""
                )
                trajectory.append(
                    {
                        "role": "assistant",
                        "action": action,
                        "action_meta": action_meta,
                        "observation": compact_observation(observation),
                    }
                )
                _append_message("assistant", compact_json(action), action_meta)

                action_error: str | None = None
                action_response: dict[str, Any] = {}
                try:
                    action_response = runtime.act(
                        episode_id, action, generation, step
                    )
                except Exception as exc:
                    action_error = repr(exc)
                status_text = str(action_response.get("status") or "ERROR")
                if action_error is not None or status_text not in {
                    "SUCCEEDED",
                    "COMPLETED",
                }:
                    _append_message(
                        "user",
                        "Tool error: Android action failed. "
                        f"action={compact_json(action)}, status={status_text!r}, "
                        f"error={action_error or status_text!r}. "
                        "Choose a different valid action based on the current UI elements.",
                    )
                    batch_failed = True
                    break

                observation = observation_value(action_response)
                if observation:
                    generation = int(observation.get("generation", generation))
                    step = int(observation.get("step", step + 1))
                else:
                    step += 1

                trajectory.append(
                    {
                        "role": "observation",
                        "observation": compact_observation(observation),
                        "status": status_text,
                    }
                )

                if args.mode == "world_model":
                    action_block = action_to_natural_language_block(
                        action, current_elements
                    )
                    observation_block = observation_to_natural_language_block(
                        observation, instruction
                    )
                    world_history.append((action_block, observation_block))

                if action.get("action_type") in {"status", "answer"}:
                    stop_hit = True
                    break

            if not stop_hit and not batch_failed and batch_samples:
                result_text = android_observation_text(
                    observation,
                    goal=instruction,
                    include_full_tree=True,
                )
                _append_message(
                    "user",
                    f"Action result: {compact_json(batch_samples[-1].get('action'))} "
                    f"-> {status_text if 'status_text' in locals() else 'UNKNOWN'}.\n\n"
                    "Current Android observation:\n"
                    + clip(result_text, args.max_obs_chars),
                )

            if stop_hit:
                break

        runtime.finalize(episode_id)
        result_payload = runtime.result(episode_id)
        status = "completed"
    except Exception as exc:
        status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        error = repr(exc)
    finally:
        if episode_id is not None:
            try:
                cleanup = runtime.destroy(episode_id)
            except Exception as exc:
                if error:
                    error += "; "
                error = (error or "") + f"destroy={exc!r}"
            finally:
                unregister_active_episode(episode_id)

    verification = result_payload.get("verification") or {}
    primary_reward = verification.get("primary_reward")
    record: dict[str, Any] = {
        "task_id": task_id,
        "task": instruction,
        "query": instruction,
        "messages": saved_messages,
        "reward": primary_reward,
        "primary_reward": primary_reward,
        "action_count": len(actions),
        "actions": actions,
        "actions_parsed": actions_parsed,
        "actions_natural_language": actions_natural_language,
        "trajectory": trajectory,
        "status": status,
        "error": error,
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cleanup_state": cleanup.get("cleanup_state") if isinstance(cleanup, dict) else None,
    }
    if args.mode == "world_model":
        record["world_model_turns"] = world_model_turns
        record["world_history"] = world_history
        record["policy_samples"] = policy_samples
        record["world_model_calls"] = world_model_calls
    return record

def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _search_trajectory_path(output_root: Path, index: int) -> Path:
    return output_root / "trajectories" / f"{int(index):08d}.json"


def _load_trajectory_records(output_root: Path) -> list[dict[str, Any]]:
    trajectory_dir = output_root / "trajectories"
    if not trajectory_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(trajectory_dir.glob("*.json")):
        match = re.search(r"(\d+)\.json$", path.name)
        if not match:
            continue
        try:
            record = _read_json(path)
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            continue
        record["index"] = int(match.group(1))
        records.append(record)
    records.sort(key=lambda item: int(item.get("index", 0)))
    return records


def load_completed_indices(output_root: Path) -> set[int]:
    return {
        int(record.get("index", -1))
        for record in _load_trajectory_records(output_root)
        if record.get("reward") is not None
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Android World Test-Time normal / world_model sampler"
    )
    parser.add_argument(
        "--master-url",
        default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL),
    )
    parser.add_argument(
        "--worker-base-url",
        default=os.environ.get(
            "ANDROID_WORLD_WORKER_BASE_URL", DEFAULT_WORKER_BASE_URL
        ),
        help="Direct Worker URL for episode create/act/destroy. Defaults to the pinned worker.",
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument(
        "--api-base-url",
        default=os.environ.get(
            "DEEPSEEK_API_BASE_URL",
            os.environ.get("TESTTIME_API_BASE_URL", DEFAULT_API_BASE_URL),
        ),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get(
            "DEEPSEEK_MODEL",
            os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL),
        ),
    )
    parser.add_argument(
        "--key-file",
        default=os.environ.get("DEEPSEEK_KEY_FILE", str(DEFAULT_KEY_FILE)),
    )
    parser.add_argument(
        "--key-index",
        "--key-line",
        dest="key_index",
        type=int,
        default=int(os.environ.get("DEEPSEEK_KEY_INDEX", str(DEFAULT_KEY_INDEX))),
    )
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--epochs",
        "--rounds",
        dest="epochs",
        type=int,
        default=1,
        help="Run the selected task set this many epochs, each in epoch_NNNN/.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get("ANDROID_WORLD_CONCURRENCY", "4")),
    )
    parser.add_argument("--max-actions", type=int, default=20)
    parser.add_argument("--max-obs-chars", type=int, default=24000)
    parser.add_argument(
        "--context-turns",
        type=int,
        default=POLICY_HISTORY_NUM_OBSERVATIONS,
    )
    parser.add_argument(
        "--max-response-tokens",
        type=int,
        default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "1024")),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(
            os.environ.get("DEEPSEEK_TEMPERATURE", POLICY_DEFAULT_TEMPERATURE)
        ),
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=float(os.environ.get("DEEPSEEK_TOP_P", POLICY_DEFAULT_TOP_P)),
    )
    parser.add_argument("--mode", choices=["normal", "world_model"], default="normal")
    parser.add_argument(
        "--policy-tool-calls",
        action="store_true",
        help="Use OpenAI function/tool schema for policy action sampling.",
    )
    parser.add_argument("--policy-samples", type=int, default=3)
    parser.add_argument(
        "--world-model-base-urls",
        default=os.environ.get(
            "AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS
        ),
    )
    parser.add_argument(
        "--world-model-model",
        default=os.environ.get(
            "AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL
        ),
    )
    parser.add_argument(
        "--world-model-api-key",
        default=os.environ.get(
            "AGENTIC_RL_WORLD_MODEL_API_KEY", DEFAULT_WORLD_MODEL_API_KEY
        ),
    )
    parser.add_argument(
        "--world-model-max-tokens",
        type=int,
        default=int(
            os.environ.get(
                "AGENTIC_RL_WORLD_MODEL_MAX_TOKENS",
                WORLD_MODEL_DEFAULT_MAX_TOKENS,
            )
        ),
    )
    parser.add_argument(
        "--world-model-temperature",
        type=float,
        default=float(
            os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6")
        ),
    )
    parser.add_argument(
        "--world-model-top-p",
        type=float,
        default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95")),
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")),
    )
    parser.add_argument("--episode-ready-timeout", type=int, default=1200)
    parser.add_argument(
        "--warm-pool-wait-timeout",
        type=int,
        default=1800,
        help=(
            "Seconds to wait for the pinned worker android_world idle warm runtimes before "
            "creating episodes. Use 0 to disable."
        ),
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument(
        "--pull-only",
        action="store_true",
        help="Only fetch/save task catalog.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="remove existing output files before running",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip samples already present in trajectories/*.json",
    )
    args = parser.parse_args()

    if int(args.epochs) > 1 and not args.probe and not args.pull_only:
        return _run_epochs_via_subprocess(args)

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    trajectory_dir = output_root / "trajectories"
    predictions_path = output_root / "predictions.json"
    judged_path = output_root / "judged.json"
    metrics_path = output_root / "metrics.json"

    existing_trajectories = (
        sorted(trajectory_dir.glob("*.json"))
        if trajectory_dir.exists()
        else []
    )
    existing_outputs = [
        path
        for path in (predictions_path, judged_path)
        if path.exists() and path.stat().st_size > 0
    ]
    if (existing_outputs or existing_trajectories) and not args.force and not args.resume:
        raise SystemExit(
            "output files already exist: "
            + ", ".join(str(path) for path in existing_outputs + [trajectory_dir])
            + ". Use --force to overwrite or --resume to continue."
        )

    if args.force:
        for path in (
            predictions_path,
            judged_path,
            metrics_path,
            output_root / "predictions.jsonl",
            output_root / "judged.jsonl",
            output_root / "manifest.jsonl",
            output_root / "summary.json",
        ):
            path.unlink(missing_ok=True)
        for path in existing_trajectories:
            path.unlink(missing_ok=True)
        for dirname in (
            "trajectories",
            "runtime_trajectories",
            "runtime_results",
            "results",
        ):
            shutil.rmtree(output_root / dirname, ignore_errors=True)

    api_key = load_api_key(Path(args.key_file), args.key_index)
    args.model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)

    catalog_runtime = RuntimeClient(args.master_url)
    runtime = RuntimeClient(args.worker_base_url or args.master_url)
    signal.signal(signal.SIGTERM, handle_stop_signal)
    signal.signal(signal.SIGINT, handle_stop_signal)

    if not args.probe and not args.pull_only and args.warm_pool_wait_timeout > 0:
        wait_for_android_world_warm_pool(
            runtime,
            required=max(1, int(args.concurrency)),
            timeout_sec=args.warm_pool_wait_timeout,
        )

    if args.probe:
        print("probing Test-Time LLM ...", flush=True)
        response = chat_completion(
            base_url=args.api_base_url,
            api_key=api_key,
            model=args.model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0.0,
            top_p=1.0,
            max_tokens=16,
            timeout=60,
        )
        content = ((response.get("choices") or [{}])[0].get("message") or {}).get(
            "content"
        )
        print(f"llm OK: {content!r}", flush=True)
        tasks = catalog_runtime.get_tasks(DEFAULT_ENVIRONMENT_ID)
        print(f"{DEFAULT_ENVIRONMENT_ID} tasks OK: {len(tasks)}", flush=True)
        return 0

    print("pulling android_world task catalog ...", flush=True)
    tasks = catalog_runtime.get_tasks(DEFAULT_ENVIRONMENT_ID)
    catalog_path = output_root / "task_catalog.json"
    catalog_path.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"pulled tasks={len(tasks)} catalog={catalog_path}", flush=True)
    if args.pull_only:
        return 0

    for catalog_index, task in enumerate(tasks, start=1):
        task["_catalog_index"] = catalog_index

    if args.task_id:
        wanted = set(args.task_id)
        tasks = [task for task in tasks if str(task["task_id"]) in wanted]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    if not tasks:
        print("no tasks selected", flush=True)
        return 2

    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    completed_indices = load_completed_indices(output_root) if args.resume else set()
    if completed_indices:
        print(
            f"resuming; skipping {len(completed_indices)} already completed trajectories",
            flush=True,
        )

    pending: list[tuple[int, dict[str, Any]]] = [
        (int(task["_catalog_index"]), task)
        for task in tasks
        if int(task["_catalog_index"]) not in completed_indices
    ]

    if not pending:
        print("nothing to do", flush=True)
    else:
        concurrency = max(1, int(args.concurrency))
        progress_started = time.monotonic()
        progress_completed = 0

        def _mark_progress(record: dict[str, Any]) -> None:
            nonlocal progress_completed
            progress_completed += 1
            total = len(pending)
            elapsed = time.monotonic() - progress_started
            percent = progress_completed / total * 100.0 if total else 0.0
            rate = progress_completed / elapsed if elapsed > 0 else 0.0
            eta = (total - progress_completed) / rate if rate > 0 else None
            print(
                f"[progress {progress_completed}/{total} {percent:.1f}%] "
                f"elapsed={format_duration(elapsed)} "
                f"eta={format_duration(eta)} "
                f"last={record.get('task_id')} reward={record.get('reward')!r}",
                flush=True,
            )

        if args.mode == "world_model":
            build_android_world_model_system_prompt()

        def _run_pending(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            index, task = item
            print(
                f"running task={task.get('task_id')} instruction={task.get('instruction')!r}",
                flush=True,
            )
            record = run_episode(
                runtime=runtime,
                task=task,
                args=args,
                api_key=api_key,
                output_root=output_root,
                run_id=run_id,
            )
            _write_json(_search_trajectory_path(output_root, index), record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            return record

        try:
            if concurrency == 1:
                for item in pending:
                    if _STOP_EVENT.is_set():
                        print("sampler stopping", flush=True)
                        break
                    record = _run_pending(item)
                    _mark_progress(record)
            else:
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    if _STOP_EVENT.is_set():
                        futures = []
                    else:
                        futures = [pool.submit(_run_pending, item) for item in pending]
                    for future in as_completed(futures):
                        record = future.result()
                        _mark_progress(record)
        finally:
            destroy_active_episodes(runtime)

    records = _load_trajectory_records(output_root)
    prediction_records = [
        {key: value for key, value in record.items() if key != "reward"}
        for record in records
    ]
    predictions_path.write_text(
        json.dumps(prediction_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    judged_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    completed = [record for record in records if record.get("reward") is not None]
    positive = [
        record
        for record in completed
        if isinstance(record.get("reward"), (int, float))
        and not isinstance(record.get("reward"), bool)
        and record["reward"] > 0
    ]
    successful = positive

    def _assistant_message_count(record: dict[str, Any]) -> int:
        return sum(
            1
            for message in (record.get("messages") or [])
            if isinstance(message, dict) and message.get("role") == "assistant"
        )

    def _world_model_call_count(record: dict[str, Any]) -> int:
        return sum(
            1
            for turn in (record.get("world_model_turns") or [])
            for candidate in (turn.get("candidates") or [])
            if isinstance(candidate, dict)
            and candidate.get("predicted_observation") is not None
        )

    metrics = {
        "model": args.model,
        "mode": args.mode,
        "master_url": args.master_url,
        "worker_base_url": args.worker_base_url,
        "environment_id": DEFAULT_ENVIRONMENT_ID,
        "total": len(records),
        "completed": len(completed),
        "positive": len(positive),
        "successful_trajectories": len(successful),
        "positive_rate": (len(positive) / len(completed)) if completed else 0.0,
        "average_actions": (
            sum(_assistant_message_count(record) for record in successful) / len(successful)
            if successful
            else 0.0
        ),
        "average_world_model_calls": (
            sum(_world_model_call_count(record) for record in successful) / len(successful)
            if successful
            else 0.0
        ),
        "turn_stats_scope": "successful trajectories only (reward > 0)",
        "output_root": str(output_root.resolve()),
        "catalog_path": str(catalog_path.resolve()),
    }
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"predictions: {predictions_path}", flush=True)
    print(f"judged: {judged_path}", flush=True)
    print(f"metrics: {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
