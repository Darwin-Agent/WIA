#!/usr/bin/env python3
"""Run the WebArena pull -> sample -> reward -> destroy loop.

The policy is an OpenAI-compatible chat-completion endpoint and the WebArena
runtime is reached through the sandbox runtime Master/Worker HTTP API.

Every private endpoint, credential location and checkpoint path is a module
level global with a non-routable placeholder default; override it with the
matching environment variable or CLI flag before running.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import shutil
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import requests


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs"

# Sandbox runtime endpoints (task catalog + episode create/act/destroy).
DEFAULT_MASTER_URL = os.environ.get(
    "SANDBOX_MASTER_URL", "http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>"
)
DEFAULT_WORKER_BASE_URL = os.environ.get("SANDBOX_WORKER_URL", "")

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

TRANS_WEB_DIR = SCRIPT_DIR / "trans" / "web"
if str(TRANS_WEB_DIR) not in sys.path:
    sys.path.insert(0, str(TRANS_WEB_DIR))
import world_model_prompt as web_pipeline  # noqa: E402

WEB_WORLD_MODEL_CONFIG = web_pipeline.load_json(TRANS_WEB_DIR / "domain_config.json")

REQUESTS_PROXIES = {"http": None, "https": None}

SYSTEM_PROMPT = """You are solving one WebArena browser task in a remote isolated runtime.
The browser and websites are remote; do not use the local machine or local tools.
The latest user message contains the complete current accessibility tree and
browser state. Screenshots are not available in this runtime, so rely on the
accessibility tree and element IDs.

In tool-call mode, use browser_action for every browser interaction. You may
return multiple browser_action tool calls in one assistant turn; they will be
executed sequentially in the given order. Only batch actions when later calls
remain safe after the earlier calls have run.

Supported action string forms include:
click [ELEMENT_ID], hover [ELEMENT_ID], type [ELEMENT_ID] [TEXT] [0],
press [Enter], scroll [down], scroll [up], goto [URL], new_tab [URL],
go_back [], go_forward [], tab_focus [INDEX], close_tab [],
click_upvote [], set_price [VALUE], gitlab_comment [TEXT], gitlab_fork [],
gitlab_status [STATUS], and stop [answer].

For Magento reports, set Period to Month for Quarter/Q tasks and Year only for
full-year tasks. Use type/fill to set the Period control exactly.
When the page shows the final requested information, submit the exact final
answer in stop [answer]. If the question asks for a brand, submit only the
brand name, for example stop [Sprite].

You have a hard browser-action budget. Avoid repeating an unchanged action.
Do not call a browser tool after the environment reports the Episode is no
longer actionable. Do not return markdown, JSON, or explanations when a plain
action string is requested.
"""



ACTION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "browser_action",
            "description": (
                "Execute one WebArena browser action against the remote browser "
                "and return the complete current accessibility tree. Use element "
                "IDs from the latest tree; screenshots are not available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": (
                            "WebArena action string, for example 'click [12]', "
                            "'type [2456] [hello] [0]', 'scroll [down]', or "
                            "'stop [Sprite]'."
                        ),
                        "maxLength": 16384,
                    }
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
]


ACTION_RE = re.compile(
    r"\b(?:click|hover|type|press|scroll|stop|goto|new_tab|go_back|go_forward|tab_focus|close_tab|click_upvote|set_price|gitlab_comment|gitlab_fork|gitlab_status)"
    r"\s*\[[^\]]*\](?:\s*\[[^\]]*\]){0,2}"
)

HISTORY_NUM_OBSERVATIONS = 3
SELECTOR_SYSTEM_PROMPT = """You are a selector for a WebArena browser agent.
Choose the single candidate most likely to complete the task correctly and efficiently.
Return only one JSON object with no markdown or commentary:
{"selected_index": <integer>}
"""

_world_model_system_prompt_cache: str | None = None


def _action_call_from_runtime(action: str) -> tuple[str, dict[str, Any]] | None:
    action = (action or "").strip()
    m = re.fullmatch(r"click\s*\[\s*(\d+)\s*\]", action)
    if m:
        return "click", {"bid": int(m.group(1))}
    m = re.fullmatch(r"hover\s*\[\s*(\d+)\s*\]", action)
    if m:
        return "hover", {"bid": int(m.group(1))}
    m = re.fullmatch(r"type\s*\[\s*(\d+)\s*\]\s*\[(.*)\]\s*\[\s*0\s*\]", action, re.DOTALL)
    if m:
        return "fill", {"bid": int(m.group(1)), "value": m.group(2)}
    m = re.fullmatch(r"press\s*\[\s*([^\]]*)\s*\]", action)
    if m:
        return "keyboard_press", {"key": m.group(1).strip()}
    m = re.fullmatch(r"scroll\s*\[\s*(down|up)\s*\]", action)
    if m:
        return "scroll", {"direction": m.group(1)}
    m = re.fullmatch(r"goto\s*\[\s*(.*)\s*\]", action, re.DOTALL)
    if m:
        return "goto", {"url": m.group(1).strip()}
    m = re.fullmatch(r"new_tab\s*\[\s*(.*)\s*\]", action, re.DOTALL)
    if m:
        return "new_tab", {"url": m.group(1).strip()}
    if re.fullmatch(r"go_back\s*\[\s*\]", action):
        return "go_back", {}
    if re.fullmatch(r"go_forward\s*\[\s*\]", action):
        return "go_forward", {}
    m = re.fullmatch(r"tab_focus\s*\[\s*(\d+)\s*\]", action)
    if m:
        return "tab_focus", {"index": int(m.group(1))}
    if re.fullmatch(r"close_tab\s*\[\s*\]", action):
        return "close_tab", {}
    if re.fullmatch(r"click_upvote\s*\[\s*\]", action):
        return "click_upvote", {}
    m = re.fullmatch(r"set_price\s*\[\s*([^\]]*)\s*\]", action, re.DOTALL)
    if m:
        return "set_price", {"value": m.group(1).strip()}
    m = re.fullmatch(r"gitlab_comment\s*\[\s*([^\]]*)\s*\]", action, re.DOTALL)
    if m:
        return "gitlab_comment", {"text": m.group(1).strip()}
    if re.fullmatch(r"gitlab_fork\s*\[\s*\]", action):
        return "gitlab_fork", {}
    m = re.fullmatch(r"gitlab_status\s*\[\s*([^\]]*)\s*\]", action, re.DOTALL)
    if m:
        return "gitlab_status", {"status": m.group(1).strip()}
    m = re.fullmatch(r"stop\s*\[(.*)\]\s*", action, re.DOTALL)
    if m:
        return "__stop__", {"answer": m.group(1).strip()}
    return None


def action_to_natural_language_block(action: str) -> str:
    """Convert a WebArena runtime action string to the trans/web NL action block."""
    parsed = _action_call_from_runtime(action)
    if parsed is None:
        return f"###[Action]\nUse unsupported WebArena action exactly as recorded: {action}"
    name, args = parsed
    if name == "__stop__":
        answer = str(args.get("answer") or "").strip()
        if answer:
            return (
                "###[Action]\n"
                "Use `stop` to finish the episode and submit the final answer.\n"
                f"- Answer: {answer}"
            )
        return "###[Action]\nUse `stop` to finish the episode and submit the current browser state."
    call_text = web_pipeline.format_call(name, args)
    natural = web_pipeline.action_to_natural_language(call_text, WEB_WORLD_MODEL_CONFIG)
    return "###[Action]\n" + natural


def actions_to_natural_language_block(actions: list[str]) -> str:
    """Convert a sequential WebArena action batch to one NL action block."""
    bodies: list[str] = []
    for action in actions:
        block = action_to_natural_language_block(action)
        if block.startswith("###[Action]\n"):
            block = block[len("###[Action]\n"):]
        bodies.append(block)
    return "###[Action]\n" + "\n\n".join(bodies)


def observation_to_natural_language_block(observation: dict[str, Any]) -> str:
    tree, url, tabs = extract_tree(observation)
    text = f"URL: {url}\nTabs: {tabs}\nAccessibility tree:\n{tree}"
    return "###[Observation]\n" + text


def action_save_metadata(action: str) -> dict[str, Any]:
    """Return raw, parsed, call, and natural-language representations.

    The raw WebArena string is what the runtime executes. The parsed/call forms
    are what the world model consumes after ``_action_call_from_runtime`` maps
    WebArena action names to the trans/web tool vocabulary.
    """
    parsed = _action_call_from_runtime(action)
    return {
        "raw_action": action,
        "parsed_action": list(parsed) if parsed else None,
        "action_call": web_pipeline.format_call(*parsed) if parsed else None,
        "natural_language_action": action_to_natural_language_block(action),
    }


def build_web_world_model_system_prompt() -> str:
    global _world_model_system_prompt_cache
    if _world_model_system_prompt_cache is not None:
        return _world_model_system_prompt_cache
    tool_calls = [
        web_pipeline.format_call("click", {"bid": 0}),
        web_pipeline.format_call("hover", {"bid": 0}),
        web_pipeline.format_call("fill", {"bid": 0, "value": "text"}),
        web_pipeline.format_call("keyboard_press", {"key": "Enter"}),
        web_pipeline.format_call("scroll", {"direction": "down"}),
        web_pipeline.format_call("goto", {"url": "https://example.com"}),
        web_pipeline.format_call("new_tab", {"url": "https://example.com"}),
        web_pipeline.format_call("go_back", {}),
        web_pipeline.format_call("go_forward", {}),
        web_pipeline.format_call("tab_focus", {"index": 0}),
        web_pipeline.format_call("close_tab", {}),
        web_pipeline.format_call("click_upvote", {}),
        web_pipeline.format_call("set_price", {"value": "29.99"}),
        web_pipeline.format_call("gitlab_comment", {"text": "Reviewed."}),
        web_pipeline.format_call("gitlab_fork", {}),
        web_pipeline.format_call("gitlab_status", {"status": "Closed"}),
        web_pipeline.format_call("stop", {}),
    ]
    fake_messages = [
        {
            "role": "user",
            "content": "###[Action]\n" + "\n".join(tool_calls),
        }
    ]
    prompt = web_pipeline.build_system_prompt(
        WEB_WORLD_MODEL_CONFIG,
        fake_messages,
        "webarena-world-model",
    )
    _world_model_system_prompt_cache = prompt
    return prompt


def _history_sequence(
    history: list[tuple[str | None, str]],
) -> list[str]:
    """Flatten world_history into obs -> act -> obs -> ... blocks.

    The first entry may be an observation-only GUI bootstrap turn, represented
    by ``(None, observation_block)``.
    """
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
    # Input sequence: goal + obs_{t-2} + act_{t-1} + obs_{t-1} + act_t.
    # ``HISTORY_NUM_OBSERVATIONS`` observations means the real history block
    # contains at most three items: obs, act, obs.
    prefix = f"###[Goal]\n{goal}" if goal else ""
    history_blocks = _history_sequence(history)[-(HISTORY_NUM_OBSERVATIONS * 2 - 1):]
    parts = [prefix] if prefix else []
    parts.extend(history_blocks)
    parts.append(action_block)
    return "\n\n".join(part for part in parts if part)


def world_model_predict(
    *,
    goal: str,
    history: list[tuple[str | None, str]],
    actions: list[str],
    base_urls: str,
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: float,
) -> str:
    action_block = actions_to_natural_language_block(actions)
    prompt = build_world_model_prompt(goal, history, action_block)
    system = build_web_world_model_system_prompt()
    urls = [item.strip() for item in re.split(r"[\s,]+", base_urls or "") if item.strip()]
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
            raw = str(message.get("content") or "")
            raw = raw.strip()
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
    history_blocks = _history_sequence(history)[-(HISTORY_NUM_OBSERVATIONS * 2 - 1):]
    if history_blocks:
        lines.append("###[History]")
        lines.extend(history_blocks)
    return "\n\n".join(lines)


def parse_selected_index(raw: str) -> tuple[int, str | None]:
    """Parse selector output and return (index, parse_error)."""
    raw = (raw or "").strip()
    if not raw:
        return 0, "empty selector output"
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            for key in ("selected_index", "index", "choice", "selected"):
                if key in data:
                    return int(data[key]), None
            return 0, f"JSON object missing selection key: {raw[:120]!r}"
        if isinstance(data, int):
            return data, None
        return 0, f"unsupported JSON selector type: {raw[:120]!r}"
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    match = re.search(
        r'["\']?(?:selected_index|index|choice)["\']?\s*[:=]\s*(\d+)',
        raw,
        re.IGNORECASE,
    )
    if match:
        return int(match.group(1)), None
    numbers = re.findall(r"\b(\d+)\b", raw)
    if numbers:
        return int(numbers[0]), None
    return 0, f"no parseable index in selector output: {raw[:120]!r}"


def select_world_model_candidate(
    *,
    goal: str,
    history: list[tuple[str | None, str]],
    candidates: list[dict[str, Any]],
    api_base_url: str,
    api_key: str,
    model: str,
    timeout: float,
) -> tuple[int, str, str | None]:
    lines = [selector_context_text(goal, history), "## Candidate Actions"]
    for index, candidate in enumerate(candidates):
        actions = candidate.get("actions") or [candidate.get("action") or ""]
        lines.append(f"{index}. Actions: " + " ; ".join(str(a) for a in actions))
        prediction = candidate.get("prediction") or "(no prediction)"
        lines.append(f"Predicted Observation:\n{prediction}")
    lines.append("Choose the single most promising candidate. Return only this JSON object: {\"selected_index\": <integer>}.")
    user_content = "\n\n".join(lines)
    response = chat_completion(
        base_url=api_base_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.0,
        top_p=1.0,
        max_tokens=32,
        timeout=timeout,
        enable_thinking=False,
    )
    choices = response.get("choices") or []
    raw = ""
    if choices:
        raw = str((choices[0].get("message") or {}).get("content") or "")
    selected, parse_error = parse_selected_index(raw)
    if 0 <= selected < len(candidates):
        return selected, raw, parse_error
    parse_error = parse_error or f"selected index out of range: {selected}"
    return 0, raw, parse_error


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
    lines = [line.strip() for line in key_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if key_index < 1 or key_index > len(lines):
        raise SystemExit(
            f"key file has {len(lines)} non-empty lines; requested key index {key_index}"
        )
    return lines[key_index - 1]


def clip(value: Any, limit: int = 24000) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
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


def extract_tree(observation: Any) -> tuple[str, str, str]:
    """Return (a11y_tree, url, tabs) from a runtime observation."""
    if not isinstance(observation, dict):
        return "", "", ""
    content = observation.get("content")
    if not isinstance(content, dict):
        content = {}
    tree = content.get("a11y_tree")
    if not isinstance(tree, str):
        tree = content.get("text", "")
    if not isinstance(tree, str):
        tree = json.dumps(tree, ensure_ascii=False)
    url = content.get("url")
    if not isinstance(url, str):
        url = observation.get("url", "")
    tabs = content.get("tabs")
    if not isinstance(tabs, list):
        tabs = [tabs] if isinstance(tabs, str) else []
    return tree, url or "", json.dumps(tabs, ensure_ascii=False)


def compact_observation(observation: Any) -> dict[str, Any]:
    tree, url, tabs = extract_tree(observation)
    return {
        "record_type": "observation",
        "generation": observation.get("generation") if isinstance(observation, dict) else None,
        "step": observation.get("step") if isinstance(observation, dict) else None,
        "kind": (
            observation.get("kind", "browser.accessibility_tree")
            if isinstance(observation, dict)
            else "browser.accessibility_tree"
        ),
        "observation_id": observation.get("observation_id") if isinstance(observation, dict) else None,
        "observation": {
            "kind": "browser.accessibility_tree",
            "url": url,
            "tabs": json.loads(tabs) if tabs else [],
            "a11y_tree": tree,
        },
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
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
    }
    if enable_thinking is not None:
        body["enable_thinking"] = enable_thinking
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if parallel_tool_calls is not None:
        body["parallel_tool_calls"] = parallel_tool_calls
    debug_timing = bool(os.environ.get("WORLD_MODEL_TIMING"))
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
            if debug_timing:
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
            if debug_timing:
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


def parse_action(text: str) -> str:
    """Extract the first valid WebArena action string from model output."""
    simple_bracket = re.compile(r"^\s*\[\s*\]\s*$")
    one_arg = re.compile(r"^\s*\[[^\]]*\]\s*$")
    two_args = re.compile(r"^\s*\[[^\]]*\]\s*\[[^\]]*\]\s*$")
    three_args = re.compile(
        r"^\s*\[[^\]]*\]\s*\[[^\]]*\]\s*\[[^\]]*\]\s*$"
    )
    no_arg_actions = {
        "go_back",
        "go_forward",
        "close_tab",
        "click_upvote",
        "gitlab_fork",
    }
    one_arg_actions = {
        "click",
        "hover",
        "press",
        "scroll",
        "goto",
        "new_tab",
        "tab_focus",
        "set_price",
        "gitlab_comment",
        "gitlab_status",
    }
    three_arg_actions = {"type"}

    type_loose = re.search(
        r"\btype\s*\[\s*(\d+)\s*\]\s*(.+)\s*\[\s*0\s*\]",
        text or "",
        re.IGNORECASE | re.DOTALL,
    )
    if type_loose:
        element_id = type_loose.group(1)
        raw_value = type_loose.group(2).strip()
        if len(raw_value) >= 2 and raw_value[0] == "[" and raw_value[-1] == "]":
            raw_value = raw_value[1:-1].strip()
        if len(raw_value) >= 2 and raw_value[0] == raw_value[-1] and raw_value[0] in {'"', "'"}:
            raw_value = raw_value[1:-1]
        return f"type [{element_id}] [{raw_value}] [0]"

    type_last_plain = re.search(
        r"\btype\s*\[\s*(\d+)\s*\]\s+(.+)\s+0\s*$",
        text or "",
        re.IGNORECASE | re.DOTALL,
    )
    if type_last_plain:
        element_id = type_last_plain.group(1)
        raw_value = type_last_plain.group(2).strip()
        if len(raw_value) >= 2 and raw_value[0] == raw_value[-1] and raw_value[0] in {'"', "'"}:
            raw_value = raw_value[1:-1]
        return f"type [{element_id}] [{raw_value}] [0]"

    for candidate in ACTION_RE.findall(text or ""):
        candidate = candidate.strip()
        match = re.match(r"([A-Za-z_]+)\s*(.*)$", candidate)
        if not match:
            continue
        name, args_text = match.group(1).lower(), match.group(2).strip()
        if name == "stop":
            stop_match = re.fullmatch(r"stop\s*\[(.*)\]\s*", candidate, re.DOTALL)
            if not stop_match:
                continue
            answer = stop_match.group(1).strip()
            return f"stop [{answer}]" if answer else "stop []"
        if name in no_arg_actions:
            if simple_bracket.match(args_text):
                return name + " []"
        elif name in one_arg_actions:
            if one_arg.match(args_text):
                return re.sub(r"\s+", " ", candidate)
        elif name in three_arg_actions:
            if three_args.match(args_text):
                return candidate
    return ""


def tool_call_to_runtime_action(name: str, arguments: dict[str, Any]) -> str:
    """Convert an OpenAI-style function tool call to a WebArena action string."""
    name = (name or "").strip().lower()
    if name == "browser_action":
        raw = str(arguments.get("action") or "").strip()
        if not raw:
            raise RuntimeError("browser_action requires a non-empty 'action'")
        parsed = parse_action(raw)
        if parsed:
            return parsed
        return raw
    # Keep the older fine-grained tools as a compatibility fallback.
    if name == "click":
        return f"click [{int(arguments['bid'])}]"
    if name == "hover":
        return f"hover [{int(arguments['bid'])}]"
    if name == "fill":
        return f"type [{int(arguments['bid'])}] [{arguments['value']}] [0]"
    if name == "keyboard_press":
        return f"press [{arguments['key']}]"
    if name == "scroll":
        return f"scroll [{arguments['direction']}]"
    if name == "goto":
        return f"goto [{arguments['url']}]"
    if name == "new_tab":
        return f"new_tab [{arguments['url']}]"
    if name == "go_back":
        return "go_back []"
    if name == "go_forward":
        return "go_forward []"
    if name == "tab_focus":
        return f"tab_focus [{int(arguments['index'])}]"
    if name == "close_tab":
        return "close_tab []"
    if name == "stop":
        answer = str(arguments.get("answer") or "").strip()
        if not answer:
            raise RuntimeError("stop tool call requires a non-empty 'answer'")
        return f"stop [{answer}]"
    return ""


def is_stop_action(action: str) -> bool:
    """Return True when the WebArena action terminates the episode."""
    return bool(re.fullmatch(r"stop\s*\[.*\]", action or "", re.DOTALL))


class RuntimeClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        return requests.request(
            method,
            self.base_url + path,
            timeout=kwargs.pop("timeout", 120),
            proxies=REQUESTS_PROXIES,
            **kwargs,
        )

    def get_tasks(self, environment_id: str = "webarena") -> list[dict[str, Any]]:
        response = self.request(
            "GET", f"/v1/environments/{environment_id}/tasks", timeout=120
        )
        if response.status_code >= 300:
            raise RuntimeError(
                f"GET tasks failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        payload = response.json()
        tasks = payload.get("tasks", []) if isinstance(payload, dict) else payload
        return [item for item in tasks if isinstance(item, dict) and item.get("task_id")]

    def create_episode(
        self,
        task_id: str,
        rollout_id: str,
        environment_id: str = "webarena",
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
                        payload = response.json()
                        details = payload.get("error") or {}
                        if isinstance(details, dict):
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

    def wait_until_ready(self, episode: dict[str, Any], timeout_sec: int = 1200) -> dict[str, Any]:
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
            f"episode {episode_id} did not become READY within {timeout_sec}s (last state: {state or 'UNKNOWN'})"
        )

    def get_observation(self, episode_id: str) -> dict[str, Any]:
        response = self.request("GET", f"/v1/episodes/{episode_id}/observation", timeout=120)
        if response.status_code >= 300:
            raise RuntimeError(
                f"GET observation failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        payload = response.json()
        return payload.get("observation") or {}

    def act(self, episode_id: str, action: str, generation: int, step: int) -> dict[str, Any]:
        body = {
            "action_id": f"tt-{episode_id}-{uuid.uuid4().hex}",
            "action_type": "webarena.browser_action.v1",
            "payload": {"action": action},
            "expected_generation": generation,
            "expected_step": step,
            "schema_version": "1",
        }
        response = self.request(
            "POST",
            f"/v1/episodes/{episode_id}/actions",
            timeout=180,
            headers={"Content-Type": "application/json"},
            json=body,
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
            timeout=30,
            headers={"Content-Type": "application/json"},
            json={},
        )
        if response.status_code >= 300:
            raise RuntimeError(
                f"POST finalize failed: HTTP {response.status_code}: {response.text[:1000]}"
            )
        return response.json()

    def result(self, episode_id: str) -> dict[str, Any]:
        response = self.request("GET", f"/v1/episodes/{episode_id}/result", timeout=120)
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


def sample_policy_actions(
    messages: list[dict[str, str]],
    args: argparse.Namespace,
    api_key: str,
) -> tuple[list[str], list[dict[str, Any] | None]]:
    request_messages = list(messages)
    if getattr(args, "policy_tool_calls", False):
        response = chat_completion(
            base_url=args.api_base_url,
            api_key=api_key,
            model=args.model,
            messages=request_messages,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_response_tokens,
            timeout=args.llm_timeout,
            tools=ACTION_TOOLS,
            tool_choice={"type": "function", "function": {"name": "browser_action"}},
            parallel_tool_calls=True,
            enable_thinking=False,
        )
        choices = response.get("choices") or []
        if not choices:
            raise RuntimeError("LLM returned no choices")
        message = choices[0].get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            actions: list[str] = []
            tool_metas: list[dict[str, Any] | None] = []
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
                action = tool_call_to_runtime_action(name, arguments)
                if not action:
                    raise RuntimeError(f"unsupported tool call: {name}({arguments!r})")
                actions.append(action)
                tool_metas.append(
                    {
                        "name": name,
                        "arguments": arguments,
                        "arguments_json": raw_arguments,
                    }
                )
            if actions:
                return actions, tool_metas

    response = chat_completion(
        base_url=args.api_base_url,
        api_key=api_key,
        model=args.model,
        messages=request_messages,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_response_tokens,
        timeout=args.llm_timeout,
        enable_thinking=False,
    )
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError("LLM returned no choices")
    message = choices[0].get("message") or {}
    raw_content = str(message.get("content") or "")
    action = parse_action(raw_content)
    if not action:
        raise RuntimeError(f"unparseable policy output: {raw_content[:500]!r}")
    return [action], [None]


def sample_world_model_turn(
    *,
    goal: str,
    messages: list[dict[str, str]],
    history: list[tuple[str | None, str]],
    args: argparse.Namespace,
    api_key: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    debug_timing = bool(os.environ.get("WORLD_MODEL_TIMING"))
    unique_actions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sample_index in range(max(1, int(args.policy_samples))):
        policy_started = time.monotonic()
        actions, policy_tool_calls = sample_policy_actions(messages, args, api_key)
        if debug_timing:
            print(
                f"[timing] policy sample={sample_index} actions={actions} "
                f"elapsed={time.monotonic() - policy_started:.2f}s",
                flush=True,
            )
        batch_key = "\n".join(actions)
        if batch_key in seen:
            if debug_timing:
                print(f"[timing] duplicate candidate skipped: {batch_key}", flush=True)
            continue
        seen.add(batch_key)
        unique_actions.append(
            {
                "kind": "final" if any(is_stop_action(a) for a in actions) else "tool",
                "actions": actions,
                "action": " ; ".join(actions),
                "policy_tool_calls": policy_tool_calls,
                "policy_tool_call": policy_tool_calls[0] if policy_tool_calls else None,
            }
        )

    if not unique_actions:
        raise RuntimeError("world-model policy produced no parseable candidates")

    if len(unique_actions) == 1:
        candidate = dict(unique_actions[0])
        candidate["prediction"] = None
        if debug_timing:
            print(
                "[timing] single unique candidate; world_model and selector skipped",
                flush=True,
            )
        return candidate, [candidate], 0

    candidates: list[dict[str, Any]] = []
    for candidate in unique_actions:
        if candidate["kind"] == "final":
            candidate["prediction"] = None
        else:
            world_started = time.monotonic()
            candidate["prediction"] = world_model_predict(
                goal=goal,
                history=history,
                actions=candidate["actions"],
                base_urls=args.world_model_base_urls,
                model=args.world_model_model,
                api_key=args.world_model_api_key,
                max_tokens=args.world_model_max_tokens,
                temperature=args.world_model_temperature,
                top_p=args.world_model_top_p,
                timeout=args.llm_timeout,
            )
            if debug_timing:
                print(
                    f"[timing] world_model actions={candidate['actions']} "
                    f"elapsed={time.monotonic() - world_started:.2f}s",
                    flush=True,
                )
        candidates.append(candidate)

    selector_started = time.monotonic()
    selected_index, selector_raw, selector_error = select_world_model_candidate(
        goal=goal,
        history=history,
        candidates=candidates,
        api_base_url=args.api_base_url,
        api_key=api_key,
        model=args.model,
        timeout=args.llm_timeout,
    )
    candidates[selected_index]["selector_raw"] = selector_raw
    candidates[selected_index]["selector_error"] = selector_error
    if debug_timing:
        print(
            f"[timing] selector candidates={len(candidates)} "
            f"selected={selected_index} raw={selector_raw!r} "
            f"error={selector_error!r} elapsed={time.monotonic() - selector_started:.2f}s",
            flush=True,
        )
    return candidates[selected_index], candidates, selected_index

def run_episode(
    *,
    runtime: RuntimeClient,
    task: dict[str, Any],
    args: argparse.Namespace,
    api_key: str,
    run_id: str,
) -> dict[str, Any]:
    task_id = str(task["task_id"])
    task_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) or "item"
    instruction = str(task.get("instruction") or "")
    rollout_id = f"testtime-{run_id}-{task_slug}-{uuid.uuid4().hex[:8]}"
    episode_id: str | None = None
    generation = 1
    step = 0
    world_history: list[tuple[str | None, str]] = []
    world_model_turns: list[dict[str, Any]] = []
    messages: list[dict[str, str]] = []
    saved_messages: list[dict[str, Any]] = []
    status = "failed"
    error: str | None = None
    result_payload: dict[str, Any] = {}
    cleanup: dict[str, Any] = {}

    limits = task.get("limits") if isinstance(task.get("limits"), dict) else {}
    max_actions = min(
        int(args.max_actions),
        int(float(limits.get("max_actions", args.max_actions))),
    )

    try:
        created = runtime.create_episode(task_id, rollout_id)
        episode_id = str(created["episode_id"])
        created = runtime.wait_until_ready(created, timeout_sec=args.episode_ready_timeout)
        initial_observation = created.get("current_observation")
        if not isinstance(initial_observation, dict) or not initial_observation:
            initial_observation = runtime.get_observation(episode_id)
        generation = int(created.get("generation", 1))
        step = int(created.get("current_step", 0))

        observation = initial_observation

        if args.mode == "world_model":
            world_history.append(
                (None, observation_to_natural_language_block(observation))
            )

        # Keep a bounded conversation so the policy remembers recent pages and
        # does not repeat the same unchanged action. The task/query message is
        # pinned and is never trimmed, so every policy sampling sees the goal.
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {instruction}"},
        ]
        saved_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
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
            max_turns = max(1, int(args.context_turns))
            if len(messages) <= 2 + max_turns * 2:
                return
            # Keep system + pinned task message, then the newest turn messages.
            messages[:] = messages[:2] + messages[-(max_turns * 2):]

        def _sample_policy_with_tool_error_feedback(
            max_retries: int = 3,
        ) -> tuple[list[str], list[dict[str, Any] | None]]:
            for _ in range(max(1, int(max_retries))):
                try:
                    return sample_policy_actions(messages, args, api_key)
                except Exception as exc:
                    _append_message(
                        "user",
                        "Tool error: the previous policy call did not produce a valid "
                        f"browser_action. Error: {exc!r}\n"
                        "Return a browser_action tool call based on the current "
                        "accessibility tree.",
                    )
            return [], []

        tree, url, tabs = extract_tree(observation)
        _append_message(
            "user",
            f"Current URL: {url}\nTabs: {tabs}\n"
            f"Current accessibility tree:\n{clip(tree, args.max_obs_chars)}",
        )

        for turn in range(max_actions):
            batch_actions: list[str] = []
            batch_policy_tool_calls: list[dict[str, Any] | None] = []

            if args.mode == "world_model":
                try:
                    selected, turn_candidates, selected_index = sample_world_model_turn(
                        goal=instruction,
                        messages=messages,
                        history=world_history,
                        args=args,
                        api_key=api_key,
                    )
                except Exception:
                    batch_actions, batch_policy_tool_calls = (
                        _sample_policy_with_tool_error_feedback()
                    )
                    selected = {
                        "kind": "tool",
                        "actions": batch_actions,
                        "action": " ; ".join(batch_actions) if batch_actions else None,
                        "prediction": None,
                        "policy_tool_calls": batch_policy_tool_calls,
                        "policy_tool_call": (
                            batch_policy_tool_calls[0] if batch_policy_tool_calls else None
                        ),
                    }
                    turn_candidates = [selected]
                    selected_index = 0
                else:
                    batch_actions = [
                        str(action) for action in selected.get("actions") or []
                    ]
                    if not batch_actions and selected.get("action"):
                        batch_actions = [str(selected.get("action"))]
                    batch_policy_tool_calls = list(
                        selected.get("policy_tool_calls") or []
                    )
                    if not batch_policy_tool_calls:
                        batch_policy_tool_calls = [
                            selected.get("policy_tool_call")
                        ]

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
                batch_actions, batch_policy_tool_calls = (
                    _sample_policy_with_tool_error_feedback()
                )

            if not batch_actions:
                _append_message(
                    "user",
                    "Tool error: no valid browser_action was produced after retries. "
                    "Continue from the current accessibility tree and return a valid "
                    "browser_action, or stop [answer] if the task is already solved.",
                )
                continue

            stop_hit = False
            batch_failed = False
            for action_index, action in enumerate(batch_actions):
                action_meta = action_save_metadata(action)
                if (
                    action_index < len(batch_policy_tool_calls)
                    and batch_policy_tool_calls[action_index] is not None
                ):
                    action_meta = {
                        **action_meta,
                        "policy_tool_call": batch_policy_tool_calls[action_index],
                    }

                _append_message("assistant", action, action_meta)

                action_error: str | None = None
                try:
                    action_response = runtime.act(episode_id, action, generation, step)
                except Exception as exc:
                    action_error = repr(exc)
                    action_response = {}
                status_text = str(action_response.get("status") or "ERROR")
                if action_error is not None or status_text not in {"SUCCEEDED", "COMPLETED"}:
                    _append_message(
                        "user",
                        "Tool error: browser_action failed. "
                        f"action={action!r}, status={status_text!r}, "
                        f"error={action_error or status_text!r}. "
                        "Choose a different valid action based on the current "
                        "accessibility tree.",
                    )
                    batch_failed = True
                    break

                observation = action_response.get("observation") or {}
                if isinstance(observation, dict) and observation:
                    generation = int(observation.get("generation", generation))
                    step = int(observation.get("step", step + 1))
                else:
                    step += 1

                if args.mode == "world_model":
                    action_block = action_to_natural_language_block(action)
                    observation_block = observation_to_natural_language_block(observation)
                    world_history.append((action_block, observation_block))

                if is_stop_action(action):
                    stop_hit = True
                    break

            if not stop_hit and not batch_failed and batch_actions:
                final_tree, final_url, final_tabs = extract_tree(observation)
                _append_message(
                    "user",
                    f"Action result: {batch_actions[-1]} -> "
                    f"{action_response.get('status', 'UNKNOWN')}.\n"
                    f"Current URL: {final_url}\nTabs: {final_tabs}\n"
                    f"Current accessibility tree:\n{clip(final_tree, args.max_obs_chars)}",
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

    verification = result_payload.get("verification") or {}
    record: dict[str, Any] = {
        "task_id": task_id,
        "task": instruction,
        "messages": saved_messages,
        "reward": verification.get("primary_reward"),
    }
    if args.mode == "world_model":
        record["world_model_turns"] = world_model_turns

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--master-url", default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL))
    parser.add_argument("--worker-base-url", default=DEFAULT_WORKER_BASE_URL or None, help="Optional direct worker URL for episode create/act/destroy; task catalog is still pulled from --master-url.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--api-base-url", default=os.environ.get("DEEPSEEK_API_BASE_URL", os.environ.get("TESTTIME_API_BASE_URL", DEFAULT_API_BASE_URL)))
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL)))
    parser.add_argument("--key-file", default=os.environ.get("DEEPSEEK_KEY_FILE", str(DEFAULT_KEY_FILE)))
    parser.add_argument("--key-index", "--key-line", dest="key_index", type=int, default=int(os.environ.get("DEEPSEEK_KEY_INDEX", str(DEFAULT_KEY_INDEX))))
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
    parser.add_argument("--concurrency", type=int, default=int(os.environ.get("WEBARENA_CONCURRENCY", "4")))
    parser.add_argument("--max-actions", type=int, default=30)
    parser.add_argument("--max-obs-chars", type=int, default=24000)
    parser.add_argument("--context-turns", type=int, default=5)
    parser.add_argument("--max-response-tokens", type=int, default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "1024")))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0")))
    parser.add_argument("--top-p", type=float, default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95")))
    parser.add_argument("--mode", choices=["normal", "world_model"], default="normal")
    parser.add_argument(
        "--policy-tool-calls",
        action="store_true",
        help="Use OpenAI function/tool schema for normal-mode policy action sampling.",
    )
    parser.add_argument("--policy-samples", type=int, default=3)
    parser.add_argument("--world-model-base-urls", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS))
    parser.add_argument("--world-model-model", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL))
    parser.add_argument("--world-model-api-key", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_API_KEY", DEFAULT_WORLD_MODEL_API_KEY))
    parser.add_argument("--world-model-max-tokens", type=int, default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "2048")))
    parser.add_argument("--world-model-temperature", type=float, default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6")))
    parser.add_argument("--world-model-top-p", type=float, default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95")))
    parser.add_argument("--llm-timeout", type=float, default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")))
    parser.add_argument("--episode-ready-timeout", type=int, default=1200)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--pull-only", action="store_true", help="Only fetch/save task catalog.")
    parser.add_argument("--force", action="store_true", help="remove existing Search-style output files before running")
    parser.add_argument("--resume", action="store_true", help="skip samples already present in trajectories/*.json")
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
        for dirname in ("trajectories", "runtime_trajectories", "runtime_results", "results"):
            shutil.rmtree(output_root / dirname, ignore_errors=True)

    api_key = load_api_key(Path(args.key_file), args.key_index)
    args.model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)

    catalog_runtime = RuntimeClient(args.master_url)
    runtime = RuntimeClient(args.worker_base_url or args.master_url)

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
            enable_thinking=False,
        )
        content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content")
        print(f"llm OK: {content!r}", flush=True)
        tasks = catalog_runtime.get_tasks("webarena")
        print(f"webarena tasks OK: {len(tasks)}", flush=True)
        return 0

    print("pulling webarena task catalog ...", flush=True)
    tasks = catalog_runtime.get_tasks("webarena")
    catalog_path = output_root / "task_catalog.json"
    catalog_path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"pulled tasks={len(tasks)} catalog={catalog_path}", flush=True)
    if args.pull_only:
        return 0

    # Stable indexes are assigned from the full catalog order so --resume does
    # not depend on --task-id/--limit filtering.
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
            # Prewarm the cached prompt outside worker threads.
            build_web_world_model_system_prompt()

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
                run_id=run_id,
            )
            _write_json(_search_trajectory_path(output_root, index), record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            return record

        if concurrency == 1:
            for item in pending:
                record = _run_pending(item)
                _mark_progress(record)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_run_pending, item) for item in pending]
                for future in as_completed(futures):
                    record = future.result()
                    _mark_progress(record)

    records = _load_trajectory_records(output_root)
    prediction_records = [
        {
            key: value
            for key, value in record.items()
            if key != "reward"
        }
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

    completed = [
        record for record in records if record.get("reward") is not None
    ]
    positive = [
        record
        for record in completed
        if isinstance(record.get("reward"), (int, float))
        and not isinstance(record.get("reward"), bool)
        and record["reward"] > 0
    ]
    failures = [record for record in records if record.get("reward") is None]
    successful = positive

    def _assistant_message_count(record: dict[str, Any]) -> int:
        return sum(
            1
            for message in (record.get("messages") or [])
            if isinstance(message, dict) and message.get("role") == "assistant"
        )

    def _unique_candidate_count(record: dict[str, Any]) -> int:
        turns = record.get("world_model_turns") or []
        return sum(
            len(turn.get("candidates") or [])
            for turn in turns
            if isinstance(turn, dict)
        )

    def _predicted_candidate_count(record: dict[str, Any]) -> int:
        turns = record.get("world_model_turns") or []
        return sum(
            1
            for turn in turns
            if isinstance(turn, dict)
            for candidate in (turn.get("candidates") or [])
            if isinstance(candidate, dict)
            and candidate.get("predicted_observation") is not None
        )

    average_policy_samples = (
        sum(
            _unique_candidate_count(record)
            if record.get("world_model_turns")
            else _assistant_message_count(record)
            for record in successful
        )
        / len(successful)
        if successful
        else 0.0
    )
    metrics = {
        "model": args.model,
        "mode": args.mode,
        "master_url": args.master_url,
        "total": len(records),
        "completed": len(completed),
        "failures": len(failures),
        "positive": len(positive),
        "successful_trajectories": len(successful),
        "positive_rate": (len(positive) / len(completed)) if completed else 0.0,
        "average_actions": (
            sum(_assistant_message_count(record) for record in successful) / len(successful)
            if successful
            else 0.0
        ),
        "average_policy_samples": average_policy_samples,
        "average_world_model_calls": (
            sum(_predicted_candidate_count(record) for record in successful) / len(successful)
            if successful
            else 0.0
        ),
        "turn_stats_scope": "successful trajectories only (reward > 0)",
        "output_root": str(output_root.resolve()),
        "catalog_path": str(catalog_path.resolve()),
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"predictions: {predictions_path}", flush=True)
    print(f"judged: {judged_path}", flush=True)
    print(f"metrics: {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
