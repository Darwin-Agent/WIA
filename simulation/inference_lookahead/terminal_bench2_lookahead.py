#!/usr/bin/env python3
"""Run the TerminalBench-2 pull -> sample -> reward -> destroy loop.

The policy is an OpenAI-compatible chat-completion endpoint and the environment
is reached through the sandbox runtime Master/Worker HTTP API. Both plain
sampling and world-model lookahead sampling are supported. Lookahead is only
enabled from the third shell action onwards; before that the first two actions
are sampled normally. The world model and selector use the latest 15 real
observations as their history window.

Every private endpoint, credential location and checkpoint path is a module
level global with a non-routable placeholder default; override it with the
matching environment variable or CLI flag before running.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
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

ENVIRONMENT_ID = "terminal_bench_2"
ACTION_TYPE = "shell.exec.v1"
DEFAULT_ACTION_TIMEOUT_SEC = 300
HISTORY_NUM_OBSERVATIONS = 10
POLICY_HISTORY_OBSERVATIONS = 20
WORLD_MODEL_START_TURN = 3

TRANS_TERMINAL_DIR = SCRIPT_DIR / "trans" / "terminal"
if str(TRANS_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TRANS_TERMINAL_DIR))
import world_model_prompt as terminal_pipeline  # noqa: E402

TERMINAL_WORLD_MODEL_CONFIG = terminal_pipeline.load_json(
    TRANS_TERMINAL_DIR / "domain_config.json"
)

REQUESTS_PROXIES = {"http": None, "https": None}

FINISH_ACTION: dict[str, Any] = {"finish": True}


def build_policy_system_prompt(
    max_actions: int,
    default_cwd: str = "/",
    allow_external_setup: bool = False,
) -> str:
    setup_policy = (
        "Network access and package installation are allowed when the task "
        "instruction requires them. Keep setup focused on completing the task."
        if allow_external_setup
        else "Do not access the network or install packages."
    )
    return f"""You are solving one {ENVIRONMENT_ID} benchmark task in a remote isolated runtime.
The task workspace is remote, not the local current directory. The default remote
working directory for this task is {default_cwd}.

The only environment tool available is the shell_exec tool. Use that tool for every
inspection, file read, file edit, test, build, validation, and git command. Do not
use local Bash, Read, Edit, Write, Glob, Grep, or any other local tool.
{setup_policy}

Commands must be non-interactive and should normally use {default_cwd} as cwd. Do not
start background processes or ask for clarification. Work directly and methodically:
1. Inspect the task workspace and relevant files or tests.
2. Complete the requested task with focused, non-interactive shell commands.
3. Run the most relevant validation available and inspect the final state.
4. You have a hard budget of {max_actions} shell actions. Reserve the final actions
   for validation. Avoid broad test suites, repeated inspection, and long output.
5. Before stopping, run the task's required validation/test command and verify that
   every required output file, sample file, or artifact has actually been created.
   Do not stop after only writing source code if the task also requires tests or
   generated output files.

Stop calling shell_exec as soon as the requested behavior is completed and validated,
or when the task clearly cannot be completed. If the Episode action limit is exhausted
or the Episode is no longer actionable, stop calling tools immediately. The outer
runner will finalize the Episode and record the official reward.
"""


ACTION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "shell_exec",
            "description": (
                f"Execute one non-interactive shell command in the remote "
                f"World Env {ENVIRONMENT_ID} Episode. The task workspace is "
                "remote; never assume the local machine is the task workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "A focused non-interactive shell command.",
                    },
                    "cwd": {
                        "type": "string",
                        "description": (
                            "Absolute remote working directory. Defaults to the "
                            "task default remote working directory."
                        ),
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": DEFAULT_ACTION_TIMEOUT_SEC,
                        "default": 120,
                        "description": (
                            "Maximum runtime in seconds before termination."
                        ),
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
]


SELECTOR_SYSTEM_PROMPT = """You are a selector for a Terminal-Bench 2 shell agent.
Choose the single candidate shell command most likely to complete the task
correctly and efficiently.
Return only one JSON object with no markdown or commentary:
{"selected_index": <integer>}
"""

_world_model_system_prompt_cache: str | None = None


def is_finish_action(action: dict[str, Any]) -> bool:
    return bool(isinstance(action, dict) and action.get("finish") is True)


def format_shell_action(action: dict[str, Any]) -> str:
    if is_finish_action(action):
        return "finish()"
    return terminal_pipeline.format_call("shell_exec", action)


def format_shell_actions(actions: list[dict[str, Any]]) -> str:
    return " ; ".join(format_shell_action(action) for action in actions)


def action_to_natural_language_block(action: dict[str, Any]) -> str:
    if is_finish_action(action):
        return "###[Action]\nUse `finish` to end the episode and stop taking actions."
    call = terminal_pipeline.format_call("bash", action)
    natural = terminal_pipeline.action_to_natural_language(
        call, TERMINAL_WORLD_MODEL_CONFIG
    )
    return "###[Action]\n" + natural


def actions_to_natural_language_block(actions: list[dict[str, Any]]) -> str:
    bodies: list[str] = []
    for action in actions:
        block = action_to_natural_language_block(action)
        if block.startswith("###[Action]\n"):
            block = block[len("###[Action]\n"):]
        bodies.append(block)
    return "###[Action]\n" + "\n\n".join(bodies)


def terminal_observation_text(observation: Any) -> str:
    if not isinstance(observation, dict):
        return str(observation or "")
    content = observation.get("content")
    if not isinstance(content, dict):
        content = {}
    cwd = content.get("cwd", observation.get("cwd", ""))
    stdout = content.get("stdout", "")
    stderr = content.get("stderr", "")
    exit_code = content.get("exit_code", "")
    if not cwd and not stdout and not stderr and exit_code in ("", None):
        return "No terminal observation is available yet; inspect the remote workspace with a shell command."
    lines = [f"cwd: {cwd}", f"exit_code: {exit_code}"]
    if stdout:
        lines.append("stdout:\n" + str(stdout))
    if stderr:
        lines.append("stderr:\n" + str(stderr))
    return "\n".join(lines)


def observation_to_natural_language_block(observation: dict[str, Any]) -> str:
    return "###[Observation]\n" + terminal_observation_text(observation)


def compact_observation(observation: Any) -> dict[str, Any]:
    if not isinstance(observation, dict):
        observation = {}
    content = observation.get("content")
    if not isinstance(content, dict):
        content = {}
    return {
        "record_type": "observation",
        "generation": observation.get("generation"),
        "step": observation.get("step"),
        "kind": observation.get("kind", "terminal"),
        "observation_id": observation.get("observation_id"),
        "observation": {
            "kind": "terminal",
            "content": {
                "cwd": content.get("cwd", ""),
                "stdout": content.get("stdout", ""),
                "stderr": content.get("stderr", ""),
                "exit_code": content.get("exit_code"),
            },
        },
    }


def merge_shell_action_response(action_response: dict[str, Any]) -> dict[str, Any]:
    """Return the terminal observation with shell action output fields merged in.

    The World Env Master returns shell action stdout/stderr/exit_code at the top
    level of the action response, while ``observation.content`` often only carries
    cwd metadata. The policy must see the real command output, so copy the
    top-level fields into ``observation.content``.
    """
    observation = action_response.get("observation")
    if not isinstance(observation, dict):
        observation = {}
    else:
        observation = dict(observation)
    content = observation.get("content")
    if not isinstance(content, dict):
        content = {}
    else:
        content = dict(content)

    cwd = (
        content.get("cwd")
        or observation.get("cwd")
        or action_response.get("cwd")
        or ""
    )
    stdout = action_response.get(
        "stdout",
        content.get("stdout", observation.get("stdout", "")),
    )
    stderr = action_response.get(
        "stderr",
        content.get("stderr", observation.get("stderr", "")),
    )
    exit_code = action_response.get(
        "exit_code",
        content.get("exit_code", observation.get("exit_code", "")),
    )
    if exit_code is None:
        exit_code = ""

    content["cwd"] = cwd
    content["stdout"] = stdout
    content["stderr"] = stderr
    content["exit_code"] = exit_code
    observation["content"] = content

    for key in ("generation", "step", "observation_id", "kind"):
        if key in action_response and key not in observation:
            observation[key] = action_response[key]
    return observation


def action_save_metadata(action: dict[str, Any]) -> dict[str, Any]:
    return {
        "raw_action": action,
        "action_call": (
            None if is_finish_action(action) else format_shell_action(action)
        ),
        "natural_language_action": action_to_natural_language_block(action),
    }


def build_terminal_world_model_system_prompt() -> str:
    global _world_model_system_prompt_cache
    if _world_model_system_prompt_cache is not None:
        return _world_model_system_prompt_cache
    fake_call = terminal_pipeline.format_call(
        "bash",
        {
            "command": "python -m pytest -q",
            "cwd": "/workspace",
            "timeout_sec": DEFAULT_ACTION_TIMEOUT_SEC,
        },
    )
    fake_messages = [
        {
            "role": "user",
            "content": "###[Action]\n" + fake_call,
        }
    ]
    prompt = terminal_pipeline.build_system_prompt(
        TERMINAL_WORLD_MODEL_CONFIG,
        fake_messages,
        "terminal-world-model",
    )
    _world_model_system_prompt_cache = prompt
    return prompt


def _history_sequence(history: list[tuple[str | None, str]]) -> list[str]:
    sequence: list[str] = []
    for action_block, observation_block in history:
        if action_block is None:
            sequence.append(observation_block)
        else:
            sequence.extend([action_block, observation_block])
    return sequence


def _history_pairs(
    history: list[tuple[str | None, str]],
) -> list[tuple[str, str]]:
    """Drop the optional initial observation and keep real action/observation pairs."""
    return [(action, observation) for action, observation in history if action is not None]


def build_world_model_prompt(
    goal: str,
    history: list[tuple[str | None, str]],
    action_block: str,
) -> str:
    # The terminal world-model prompt uses the trans/terminal turn-marker layout:
    # **Turn 1 User** (goal + first action), **Turn 1 Assistant** (observation), ...
    prefix = f"###[Goal]\n{goal}" if goal else ""
    selected = _history_pairs(history)[-HISTORY_NUM_OBSERVATIONS:]
    return terminal_pipeline.format_prompt_with_turn_markers(
        prefix, selected, action_block
    )


def world_model_predict(
    *,
    goal: str,
    history: list[tuple[str | None, str]],
    actions: list[dict[str, Any]],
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
    system = build_terminal_world_model_system_prompt()
    urls = [item.strip() for item in re.split(r"[\s,]+", base_urls or "") if item.strip()]
    if not urls:
        raise RuntimeError("world model base URLs are empty")
    random.shuffle(urls)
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
        -(HISTORY_NUM_OBSERVATIONS * 2 - 1):
    ]
    if history_blocks:
        lines.append("###[History]")
        lines.extend(history_blocks)
    return "\n\n".join(lines)


def parse_selected_index(raw: str) -> tuple[int, str | None]:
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
        actions = candidate.get("actions") or [candidate.get("action") or {}]
        if isinstance(actions, dict):
            actions = [actions]
        lines.append(f"{index}. Actions: " + format_shell_actions(actions))
        prediction = candidate.get("prediction") or "(no prediction)"
        lines.append(f"Predicted Observation:\n{prediction}")
    lines.append(
        "Choose the single most promising candidate. Return only this JSON "
        'object: {"selected_index": <integer>}.'
    )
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

    import shutil

    api_key = load_api_key(Path(args.key_file), args.key_index)
    args.model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)

    catalog_runtime = RuntimeClient(args.master_url)
    runtime = RuntimeClient(args.worker_base_url or args.master_url)

    print(f"pulling {ENVIRONMENT_ID} task catalog ...", flush=True)
    tasks = catalog_runtime.get_tasks(ENVIRONMENT_ID)
    print(f"pulled tasks={len(tasks)}", flush=True)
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

    concurrency = max(1, int(args.concurrency))
    if args.mode == "world_model":
        build_terminal_world_model_system_prompt()

    epoch_roots: list[tuple[int, Path]] = []
    for epoch in range(1, epochs + 1):
        epoch_root = base_root / f"epoch_{epoch:04d}"
        epoch_root.mkdir(parents=True, exist_ok=True)
        catalog_path = epoch_root / "task_catalog.json"
        trajectory_dir = epoch_root / "trajectories"
        predictions_path = epoch_root / "predictions.json"
        judged_path = epoch_root / "judged.json"
        metrics_path = epoch_root / "metrics.json"

        if args.force:
            for path in (
                predictions_path,
                judged_path,
                metrics_path,
                epoch_root / "predictions.jsonl",
                epoch_root / "judged.jsonl",
                catalog_path,
                trajectory_dir,
            ):
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.exists():
                    path.unlink()
            epoch_root.mkdir(parents=True, exist_ok=True)
            catalog_path.write_text(
                json.dumps(tasks, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        else:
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
            if (
                (existing_outputs or existing_trajectories)
                and not args.resume
            ):
                raise SystemExit(
                    "output files already exist: "
                    + ", ".join(
                        str(path) for path in existing_outputs + [trajectory_dir]
                    )
                    + ". Use --force to overwrite or --resume to continue."
                )
            if not catalog_path.exists():
                catalog_path.write_text(
                    json.dumps(tasks, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )

        epoch_roots.append((epoch, epoch_root))

    work_items: list[tuple[int, Path, int, dict[str, Any]]] = []
    epoch_totals: dict[int, int] = {}
    for epoch, epoch_root in epoch_roots:
        completed_indices = (
            load_completed_indices(epoch_root) if args.resume else set()
        )
        items = []
        for task in tasks:
            index = int(task["_catalog_index"])
            if index in completed_indices:
                continue
            items.append((epoch, epoch_root, index, task))
        epoch_totals[epoch] = len(items)
        work_items.extend(items)

    def _run_epoch_item(
        item: tuple[int, Path, int, dict[str, Any]],
    ) -> tuple[int, dict[str, Any]]:
        epoch, epoch_root, index, task = item
        epoch_run_id = f"{base_run_id}-epoch-{epoch:04d}"
        print(
            f"[epoch {epoch}] running task={task.get('task_id')} "
            f"instruction={task.get('instruction')!r}",
            flush=True,
        )
        record = run_episode(
            runtime=runtime,
            task=task,
            args=args,
            api_key=api_key,
            run_id=epoch_run_id,
        )
        _write_json(_search_trajectory_path(epoch_root, index), record)
        print(
            f"[epoch {epoch}] {json.dumps(record, ensure_ascii=False)}",
            flush=True,
        )
        return epoch, record

    progress_started = time.monotonic()
    epoch_started = {epoch: progress_started for epoch, _ in epoch_roots}
    epoch_done = {epoch: 0 for epoch, _ in epoch_roots}
    epoch_elapsed: dict[int, float] = {}

    def _mark_progress(epoch: int, record: dict[str, Any]) -> None:
        epoch_done[epoch] += 1
        total = epoch_totals[epoch]
        done = epoch_done[epoch]
        elapsed = time.monotonic() - epoch_started[epoch]
        percent = done / total * 100.0 if total else 0.0
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else None
        print(
            f"[epoch {epoch} progress {done}/{total} {percent:.1f}%] "
            f"elapsed={format_duration(elapsed)} "
            f"eta={format_duration(eta)} "
            f"last={record.get('task_id')} reward={record.get('reward')!r}",
            flush=True,
        )

    if not work_items:
        print("nothing to do", flush=True)
        for epoch, epoch_root in epoch_roots:
            _finalize_epoch_outputs(epoch_root, args)
            epoch_elapsed[epoch] = 0.0
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {
                pool.submit(_run_epoch_item, item): item
                for item in work_items
            }
            for future in as_completed(futures):
                item = futures[future]
                epoch, epoch_root, index, task = item
                try:
                    completed_epoch, record = future.result()
                except Exception as exc:
                    completed_epoch = epoch
                    record = {
                        "task_id": task.get("task_id"),
                        "task": task.get("instruction"),
                        "messages": [],
                        "reward": None,
                        "_worker_error": repr(exc),
                    }
                    print(
                        f"[epoch {epoch}] worker failed task={task.get('task_id')} "
                        f"error={exc!r}",
                        flush=True,
                    )
                _mark_progress(completed_epoch, record)
                if epoch_done[completed_epoch] == epoch_totals[completed_epoch]:
                    epoch_root_for_metric = dict(epoch_roots)[completed_epoch]
                    _finalize_epoch_outputs(epoch_root_for_metric, args)
                    epoch_elapsed[completed_epoch] = (
                        time.monotonic() - epoch_started[completed_epoch]
                    )
                    print(
                        f"[epoch {completed_epoch}] finished "
                        f"elapsed={format_duration(epoch_elapsed[completed_epoch])}",
                        flush=True,
                    )

    summary: list[dict[str, Any]] = []
    exit_code = 0
    for epoch, epoch_root in epoch_roots:
        summary.append(
            {
                "epoch": epoch,
                "run_id": f"{base_run_id}-epoch-{epoch:04d}",
                "output_root": str(epoch_root),
                "returncode": 0,
                "elapsed_sec": epoch_elapsed.get(epoch, 0.0),
            }
        )

    summary_path = base_root / "epochs_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"epochs summary: {summary_path}", flush=True)
    return exit_code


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


def _coerce_timeout(value: Any) -> int:
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid timeout_sec: {value!r}") from exc
    if timeout <= 0:
        raise RuntimeError(f"timeout_sec must be positive: {value!r}")
    return int(timeout)


def _extract_string_field(text: str, key: str) -> str | None:
    match = re.search(rf'"{re.escape(key)}"\s*:\s*"', text)
    if not match:
        return None
    i = match.end()
    out: list[str] = []
    while i < len(text):
        char = text[i]
        if char == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            if nxt == '"':
                out.append('"')
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
            if nxt == "/":
                out.append("/")
                i += 2
                continue
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt == "'":
                out.append("'")
                i += 2
                continue
            out.append("\\")
            i += 1
            continue
        if char == '"':
            break
        out.append(char)
        i += 1
    return "".join(out)


def _parse_tool_call_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if not isinstance(raw_arguments, str):
        raise RuntimeError(
            f"tool-call arguments must be an object: {raw_arguments!r}"
        )
    raw = raw_arguments.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()

    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        try:
            value = ast.literal_eval(raw)
        except (SyntaxError, ValueError):
            value = None
    if isinstance(value, dict):
        return value

    command = _extract_string_field(raw, "command")
    if command is None:
        raise RuntimeError(f"invalid tool-call arguments: {raw_arguments!r}")
    result: dict[str, Any] = {"command": command}
    cwd = _extract_string_field(raw, "cwd")
    if cwd is not None:
        result["cwd"] = cwd
    timeout_match = re.search(
        rf'"{re.escape("timeout_sec")}"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
        raw,
    )
    if timeout_match:
        result["timeout_sec"] = _coerce_timeout(timeout_match.group(1))
    return result


def tool_call_to_terminal_action(
    name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    name = (name or "").strip().lower()
    if name in {"shell_exec", "bash"}:
        command = str(arguments.get("command") or "").strip()
        if not command:
            raise RuntimeError("shell_exec requires a non-empty 'command'")
        if "\x00" in command:
            raise RuntimeError("shell_exec command must not contain NUL")
        action: dict[str, Any] = {"command": command}
        if arguments.get("cwd") is not None:
            cwd = str(arguments["cwd"]).strip()
            if cwd:
                action["cwd"] = cwd
        if arguments.get("timeout_sec") is not None:
            action["timeout_sec"] = _coerce_timeout(arguments["timeout_sec"])
        return action
    if name == "finish":
        return dict(FINISH_ACTION)
    raise RuntimeError(f"unsupported tool call: {name}({arguments!r})")


def _strip_thinking_text(text: str) -> str:
    """Remove common reasoning-prefix text before parsing tool calls."""
    text = text or ""
    text = re.sub(
        r"<thinking>.*?</thinking>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    marker = "</think>"
    idx = text.rfind(marker)
    if idx != -1:
        text = text[idx + len(marker):]
    return text.strip()


def _find_matching_paren(text: str, open_index: int) -> int | None:
    """Return the matching ')' index for an opening '(' at open_index."""
    depth = 0
    quote: str | None = None
    escaped = False
    for index in range(open_index, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"\'", "\""}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_top_level_commas(body: str) -> list[str]:
    """Split on commas that are not inside quotes or nested parentheses."""
    parts: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    escaped = False
    for index, char in enumerate(body):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"\'", "\""}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            parts.append(body[start:index].strip())
            start = index + 1
    tail = body[start:].strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _parse_text_value(raw: str) -> Any:
    raw = raw.strip()
    if not raw:
        return ""
    try:
        value = json.loads(raw)
        if value is not None:
            return value
    except Exception:
        pass
    try:
        return ast.literal_eval(raw)
    except Exception:
        pass
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"\'", "\""}:
        return raw[1:-1]
    return raw


def _iter_shell_call_bodies(text: str) -> list[str]:
    """Return bodies of shell_exec(...)/bash(...) calls using balanced parens."""
    bodies: list[str] = []
    pattern = re.compile(r"(?:shell_exec|bash)\s*\(", re.IGNORECASE)
    pos = 0
    while pos < len(text):
        match = pattern.search(text, pos)
        if not match:
            break
        open_index = match.end() - 1
        close_index = _find_matching_paren(text, open_index)
        if close_index is None:
            pos = open_index + 1
            continue
        bodies.append(text[open_index + 1:close_index].strip())
        pos = close_index + 1
    return bodies


def _parse_named_call_args(body: str) -> dict[str, Any]:
    args: dict[str, Any] = {}
    for part in _split_top_level_commas(body):
        if not part or "=" not in part:
            continue
        key, raw = part.split("=", 1)
        key = key.strip().strip("\'\"")
        if key:
            args[key] = _parse_text_value(raw)
    return args


def _iter_json_objects(text: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _end = decoder.raw_decode(text[match.start():])
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            objects.append(value)
    return objects


def _actions_from_json_object(obj: dict[str, Any]) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []

    def append_action(action: dict[str, Any]) -> None:
        signature = json.dumps(action, ensure_ascii=False, sort_keys=True)
        if signature not in _json_action_signatures:
            _json_action_signatures.add(signature)
            actions.append(action)

    if isinstance(obj.get("command"), str):
        try:
            append_action(tool_call_to_terminal_action("shell_exec", obj))
        except RuntimeError:
            pass

    tool_calls = obj.get("tool_calls")
    if isinstance(tool_calls, list):
        for tool_call in tool_calls:
            if isinstance(tool_call, dict):
                function = tool_call.get("function")
                if isinstance(function, dict):
                    name = str(function.get("name") or "")
                    raw_arguments = function.get("arguments") or "{}"
                    if not isinstance(raw_arguments, str):
                        raw_arguments = json.dumps(raw_arguments, ensure_ascii=False)
                    try:
                        arguments = _parse_tool_call_arguments(raw_arguments)
                        append_action(tool_call_to_terminal_action(name, arguments))
                    except RuntimeError:
                        pass

    function = obj.get("function")
    if isinstance(function, dict):
        name = str(function.get("name") or "")
        raw_arguments = function.get("arguments") or "{}"
        if not isinstance(raw_arguments, str):
            raw_arguments = json.dumps(raw_arguments, ensure_ascii=False)
        try:
            arguments = _parse_tool_call_arguments(raw_arguments)
            append_action(tool_call_to_terminal_action(name, arguments))
        except RuntimeError:
            pass

    name = obj.get("name")
    if isinstance(name, str) and name:
        arguments = obj.get("arguments") or {}
        if isinstance(arguments, str):
            arguments = _parse_tool_call_arguments(arguments)
        if isinstance(arguments, dict):
            try:
                append_action(tool_call_to_terminal_action(name, arguments))
            except RuntimeError:
                pass

    return actions


def parse_terminal_actions_from_text(text: str) -> list[dict[str, Any]]:
    """Best-effort fallback for non-tool-call policy output."""
    text = _strip_thinking_text(text)
    if not text:
        return []

    actions: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_action(action: dict[str, Any]) -> None:
        signature = json.dumps(action, ensure_ascii=False, sort_keys=True)
        if signature not in seen:
            seen.add(signature)
            actions.append(action)

    for body in _iter_shell_call_bodies(text):
        args = _parse_named_call_args(body)
        if not args.get("command"):
            continue
        try:
            add_action(tool_call_to_terminal_action("shell_exec", args))
        except RuntimeError:
            continue
    if actions:
        return actions

    global _json_action_signatures
    _json_action_signatures = set()
    for obj in _iter_json_objects(text):
        for action in _actions_from_json_object(obj):
            add_action(action)
    if actions:
        return actions

    for match in re.finditer(
        r"```(?:bash|sh|shell)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL
    ):
        command = match.group(1).strip()
        if command:
            try:
                add_action(
                    tool_call_to_terminal_action("shell_exec", {"command": command})
                )
            except RuntimeError:
                continue
    if actions:
        return actions

    if re.search(r"\b(?:finish|finished)\b", text, re.IGNORECASE):
        return [dict(FINISH_ACTION)]
    return []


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

    def get_tasks(
        self, environment_id: str = ENVIRONMENT_ID
    ) -> list[dict[str, Any]]:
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
        environment_id: str = ENVIRONMENT_ID,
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

    def wait_until_ready(
        self, episode: dict[str, Any], timeout_sec: int = 1200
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
        payload = response.json()
        return payload.get("observation") or {}

    def act(
        self,
        episode_id: str,
        action: dict[str, Any],
        generation: int,
        step: int,
    ) -> dict[str, Any]:
        payload = {key: value for key, value in action.items() if key != "finish"}
        body = {
            "action_id": f"tt-{episode_id}-{uuid.uuid4().hex}",
            "action_type": ACTION_TYPE,
            "payload": payload,
            "expected_generation": generation,
            "expected_step": step,
            "schema_version": "1",
        }
        response = self.request(
            "POST",
            f"/v1/episodes/{episode_id}/actions",
            timeout=360,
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
) -> tuple[list[dict[str, Any]], list[dict[str, Any] | None]]:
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
            tool_choice="auto",
            parallel_tool_calls=True,
            enable_thinking=False,
        )
        choices = response.get("choices") or []
        if not choices:
            raise RuntimeError("LLM returned no choices")
        message = choices[0].get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            actions: list[dict[str, Any]] = []
            tool_metas: list[dict[str, Any] | None] = []
            for tool_call in tool_calls:
                function = tool_call.get("function") or {}
                name = str(function.get("name") or "")
                raw_arguments = function.get("arguments") or "{}"
                if not isinstance(raw_arguments, str):
                    raw_arguments = json.dumps(raw_arguments, ensure_ascii=False)
                arguments = _parse_tool_call_arguments(raw_arguments)
                action = tool_call_to_terminal_action(name, arguments)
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

        raw_content = str(message.get("content") or "")
        fallback_actions = parse_terminal_actions_from_text(raw_content)
        if fallback_actions:
            return fallback_actions, [None] * len(fallback_actions)
        if not raw_content.strip():
            return [dict(FINISH_ACTION)], [None]
        raise RuntimeError(f"policy returned no valid tool call: {raw_content[:500]!r}")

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
    actions = parse_terminal_actions_from_text(raw_content)
    if not actions and not raw_content.strip():
        actions = [dict(FINISH_ACTION)]
    if not actions:
        raise RuntimeError(f"unparseable policy output: {raw_content[:500]!r}")
    return actions, [None] * len(actions)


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
    policy_errors: list[str] = []
    for sample_index in range(max(1, int(args.policy_samples))):
        policy_started = time.monotonic()
        try:
            actions, policy_tool_calls = sample_policy_actions(messages, args, api_key)
        except Exception as exc:
            policy_errors.append(repr(exc))
            if debug_timing:
                print(
                    f"[timing] policy sample={sample_index} error={exc!r} "
                    f"elapsed={time.monotonic() - policy_started:.2f}s",
                    flush=True,
                )
            continue
        if debug_timing:
            print(
                f"[timing] policy sample={sample_index} actions={actions} "
                f"elapsed={time.monotonic() - policy_started:.2f}s",
                flush=True,
            )
        batch_key = json.dumps(actions, ensure_ascii=False, sort_keys=True)
        if batch_key in seen:
            if debug_timing:
                print(f"[timing] duplicate candidate skipped: {batch_key}", flush=True)
            continue
        seen.add(batch_key)
        unique_actions.append(
            {
                "kind": "final" if any(is_finish_action(a) for a in actions) else "tool",
                "actions": actions,
                "action": format_shell_actions(actions),
                "policy_tool_calls": policy_tool_calls,
                "policy_tool_call": policy_tool_calls[0] if policy_tool_calls else None,
            }
        )

    if not unique_actions:
        raise RuntimeError(
            "world-model policy produced no parseable candidates: "
            + ("; ".join(policy_errors[:3]) or "no policy samples succeeded")
        )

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
            try:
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
            except Exception as exc:
                candidate["prediction"] = (
                    f"[WORLD_MODEL_ERROR] failed to predict observation: {exc!r}"
                )
                candidate["world_model_error"] = repr(exc)
            if debug_timing:
                print(
                    f"[timing] world_model actions={candidate['actions']} "
                    f"elapsed={time.monotonic() - world_started:.2f}s",
                    flush=True,
                )
        candidates.append(candidate)

    selector_started = time.monotonic()
    try:
        selected_index, selector_raw, selector_error = select_world_model_candidate(
            goal=goal,
            history=history,
            candidates=candidates,
            api_base_url=args.api_base_url,
            api_key=api_key,
            model=args.model,
            timeout=args.llm_timeout,
        )
    except Exception as exc:
        selected_index = 0
        selector_raw = ""
        selector_error = repr(exc)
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
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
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
    default_cwd = str(metadata.get("workdir") or metadata.get("cwd") or "/")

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
        obs_content = (
            observation.get("content")
            if isinstance(observation, dict) and isinstance(observation.get("content"), dict)
            else {}
        )
        if obs_content.get("cwd"):
            default_cwd = str(obs_content["cwd"])

        if args.mode == "world_model":
            world_history.append(
                (None, observation_to_natural_language_block(observation))
            )

        system_prompt = build_policy_system_prompt(
            max_actions,
            default_cwd=default_cwd,
            allow_external_setup=bool(metadata.get("allow_internet")),
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Task ID: {task_id}\n"
                    f"Environment ID: {ENVIRONMENT_ID}\n"
                    f"Default remote working directory: {default_cwd}\n"
                    f"Task instruction:\n{clip(instruction, args.max_obs_chars)}"
                ),
            },
        ]
        saved_messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Task ID: {task_id}\n"
                    f"Environment ID: {ENVIRONMENT_ID}\n"
                    f"Default remote working directory: {default_cwd}\n"
                    f"Task instruction:\n{instruction}"
                ),
            },
        ]

        def _append_message(
            role: str,
            content: str,
            action_meta: dict[str, Any] | None = None,
        ) -> None:
            message: dict[str, Any] = {"role": role, "content": content}
            if role == "assistant" and action_meta is not None:
                message["action_call"] = action_meta.get("action_call")
                message["natural_language_action"] = action_meta.get(
                    "natural_language_action"
                )
                message["raw_action"] = action_meta.get("raw_action")
            messages.append({"role": role, "content": content})
            saved_messages.append(message)
            policy_history_messages = int(POLICY_HISTORY_OBSERVATIONS) * 2
            if len(messages) <= 2 + policy_history_messages:
                return
            messages[:] = messages[:2] + messages[-policy_history_messages:]

        def _sample_policy_with_tool_error_feedback(
            max_retries: int = 3,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any] | None]]:
            for _ in range(max(1, int(max_retries))):
                try:
                    return sample_policy_actions(messages, args, api_key)
                except Exception as exc:
                    _append_message(
                        "user",
                        "Tool error: the previous policy call did not produce a valid "
                        f"shell_exec tool call. Error: {exc!r}\n"
                        "Return a shell_exec tool call based on the current terminal "
                        "state. If the task is already solved or clearly cannot be "
                        "completed, stop calling tools and return 'finished'.",
                    )
            return [], []

        _append_message(
            "user",
            "Initial remote observation:\n"
            f"{clip(terminal_observation_text(observation), args.max_obs_chars)}",
        )

        for turn in range(max_actions):
            batch_actions: list[dict[str, Any]] = []
            batch_policy_tool_calls: list[dict[str, Any] | None] = []
            world_model_used = (
                args.mode == "world_model"
                and (turn + 1) >= int(args.world_model_start_turn)
            )

            if world_model_used:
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
                        "action": format_shell_actions(batch_actions) if batch_actions else None,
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
                        dict(action) for action in selected.get("actions") or []
                    ]
                    if not batch_actions and selected.get("action"):
                        maybe = parse_terminal_actions_from_text(str(selected.get("action")))
                        batch_actions = maybe
                    batch_policy_tool_calls = list(
                        selected.get("policy_tool_calls") or []
                    )
                    if not batch_policy_tool_calls:
                        batch_policy_tool_calls = [selected.get("policy_tool_call")]

                world_model_turns.append(
                    {
                        "turn": turn + 1,
                        "selected_id": selected_index,
                        "world_model_used": True,
                        "candidates": [
                            {
                                "id": candidate_index,
                                "kind": candidate.get("kind"),
                                "actions": candidate.get("actions"),
                                "predicted_observation": candidate.get("prediction"),
                                "world_model_error": candidate.get("world_model_error"),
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
                    "Tool error: no valid shell_exec was produced after retries. "
                    "Continue from the current terminal state and return a valid "
                    "shell_exec. If the task is already solved or clearly cannot be "
                    "completed, stop calling tools and return 'finished'.",
                )
                continue

            stop_hit = False
            batch_failed = False
            for action_index, action in enumerate(batch_actions):
                if not isinstance(action, dict):
                    _append_message(
                        "user",
                        "Tool error: policy produced an invalid shell action "
                        f"value: {action!r}.",
                    )
                    batch_failed = True
                    break
                action_meta = action_save_metadata(action)
                if (
                    action_index < len(batch_policy_tool_calls)
                    and batch_policy_tool_calls[action_index] is not None
                ):
                    action_meta = {
                        **action_meta,
                        "policy_tool_call": batch_policy_tool_calls[action_index],
                    }

                _append_message(
                    "assistant",
                    format_shell_action(action),
                    action_meta,
                )

                if is_finish_action(action):
                    stop_hit = True
                    break

                action_error: str | None = None
                try:
                    action_response = runtime.act(
                        episode_id, action, generation, step
                    )
                except Exception as exc:
                    action_error = repr(exc)
                    action_response = {}

                observation = merge_shell_action_response(action_response)
                if action_error is None and isinstance(action_response, dict):
                    next_step = step + 1
                    if isinstance(observation, dict) and observation:
                        generation = int(observation.get("generation", generation))
                        returned_step = observation.get("step")
                        if returned_step is not None:
                            try:
                                returned_step = int(returned_step)
                            except (TypeError, ValueError):
                                returned_step = next_step
                            next_step = max(next_step, returned_step)
                    step = next_step

                status_text = str(action_response.get("status") or "ERROR")
                if action_error is not None or status_text not in {"SUCCEEDED", "COMPLETED"}:
                    _append_message(
                        "user",
                        "Tool error: shell_exec failed. "
                        f"action={action!r}, status={status_text!r}, "
                        f"error={action_error or status_text!r}. "
                        "Choose a different valid shell command based on the "
                        "current terminal state.",
                    )
                    batch_failed = True
                    break

                if args.mode == "world_model":
                    action_block = action_to_natural_language_block(action)
                    observation_block = observation_to_natural_language_block(observation)
                    world_history.append((action_block, observation_block))

            if not stop_hit and not batch_failed and batch_actions:
                _append_message(
                    "user",
                    f"Action result: {format_shell_action(batch_actions[-1])} -> "
                    f"{action_response.get('status', 'UNKNOWN')}.\n"
                    f"Current terminal state:\n"
                    f"{clip(terminal_observation_text(observation), args.max_obs_chars)}",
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


def _finalize_epoch_outputs(
    output_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    predictions_path = output_root / "predictions.json"
    judged_path = output_root / "judged.json"
    metrics_path = output_root / "metrics.json"
    catalog_path = output_root / "task_catalog.json"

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
    failures = [record for record in records if record.get("reward") is None]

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
            for record in records
        )
        / len(records)
        if records
        else 0.0
    )
    metrics = {
        "model": args.model,
        "mode": args.mode,
        "master_url": args.master_url,
        "environment_id": ENVIRONMENT_ID,
        "total": len(records),
        "completed": len(completed),
        "failures": len(failures),
        "positive": len(positive),
        "positive_rate": (len(positive) / len(completed)) if completed else 0.0,
        "average_actions": (
            sum(_assistant_message_count(record) for record in records) / len(records)
            if records
            else 0.0
        ),
        "average_policy_samples": average_policy_samples,
        "average_world_model_calls": (
            sum(_predicted_candidate_count(record) for record in records) / len(records)
            if records
            else 0.0
        ),
        "world_model_start_turn": args.world_model_start_turn,
        "output_root": str(output_root.resolve()),
        "catalog_path": str(catalog_path.resolve()),
    }
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"predictions: {predictions_path}", flush=True)
    print(f"judged: {judged_path}", flush=True)
    print(f"metrics: {metrics_path}", flush=True)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--master-url",
        default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL),
    )
    parser.add_argument(
        "--worker-base-url",
        default=DEFAULT_WORKER_BASE_URL or None,
        help=(
            "Optional direct worker URL for episode create/act/destroy; task "
            "catalog is still pulled from --master-url."
        ),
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
            "DEEPSEEK_MODEL", os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL)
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
        default=int(os.environ.get("TERMINAL_CONCURRENCY", "16")),
    )
    parser.add_argument("--max-actions", type=int, default=50)
    parser.add_argument("--max-obs-chars", type=int, default=24000)
    parser.add_argument("--context-turns", type=int, default=10)
    parser.add_argument(
        "--max-response-tokens",
        type=int,
        default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "8192")),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0")),
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95")),
    )
    parser.add_argument(
        "--mode", choices=["normal", "world_model"], default="normal"
    )
    parser.add_argument(
        "--policy-tool-calls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use OpenAI function/tool schema for policy action sampling.",
    )
    parser.add_argument("--policy-samples", type=int, default=3)
    parser.add_argument(
        "--world-model-start-turn",
        type=int,
        default=WORLD_MODEL_START_TURN,
        help="First action number from which world-model enhancement is enabled.",
    )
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
        default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "2048")),
    )
    parser.add_argument(
        "--world-model-temperature",
        type=float,
        default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6")),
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
        sorted(trajectory_dir.glob("*.json")) if trajectory_dir.exists() else []
    )
    existing_outputs = [
        path
        for path in (predictions_path, judged_path)
        if path.exists() and path.stat().st_size > 0
    ]
    if (
        (existing_outputs or existing_trajectories)
        and not args.force
        and not args.resume
    ):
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
            output_root / "task_catalog.json",
            trajectory_dir,
        ):
            if path.is_dir():
                import shutil

                shutil.rmtree(path, ignore_errors=True)
            elif path.exists():
                path.unlink()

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
        content = (
            (response.get("choices") or [{}])[0].get("message") or {}
        ).get("content")
        print(f"llm OK: {content!r}", flush=True)
        tasks = catalog_runtime.get_tasks(ENVIRONMENT_ID)
        print(f"{ENVIRONMENT_ID} tasks OK: {len(tasks)}", flush=True)
        return 0

    print(f"pulling {ENVIRONMENT_ID} task catalog ...", flush=True)
    tasks = catalog_runtime.get_tasks(ENVIRONMENT_ID)
    catalog_path = output_root / "task_catalog.json"
    catalog_path.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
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
            build_terminal_world_model_system_prompt()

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

    _finalize_epoch_outputs(output_root, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
