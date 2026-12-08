"""AWM reward: task-completion judge plus format/process signals."""
from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Dict, Optional

import httpx
from openai import AsyncOpenAI

from awm_rl.agent import parse_tool_calls


def _disable_http_proxy_env() -> None:
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"


_disable_http_proxy_env()


DEFAULT_JUDGE_MODEL = os.environ.get("WM_JUDGE_MODEL", os.environ.get("JUDGE_MODEL", "DeepSeek-V4-Flash"))
DEFAULT_JUDGE_BASE_URL = os.environ.get("WM_JUDGE_BASE_URL", os.environ.get("JUDGE_BASE_URL", "http://<JUDGE_HOST>:<JUDGE_PORT>/v1"))
DEFAULT_JUDGE_API_KEY = os.environ.get("WM_JUDGE_API_KEY", os.environ.get("JUDGE_API_KEY", "EMPTY"))
DEFAULT_JUDGE_MAX_TOKENS = int(os.environ.get("WM_JUDGE_MAX_TOKENS", "32"))
DEFAULT_JUDGE_CONCURRENCY = int(os.environ.get("WM_JUDGE_CONCURRENCY", os.environ.get("JUDGE_CONCURRENCY", "128")))
DEFAULT_MAX_TOOL_CALLS_PER_TURN = int(os.environ.get("AGENTIC_RL_MAX_TOOL_CALLS_PER_TURN", "1"))

JUDGE_PROMPT_0_5 = """You are an objective evaluator for a multi-turn MCP tool-use agent.

Evaluate the agent's complete trajectory, not only its final answer.

Benchmark evaluation criteria:
{criteria}

Scoring weights:
- Success probability: 80%
- Execution efficiency: 20%

Scoring rules:
- Treat the benchmark criteria as ground truth when it is provided.
- A fluent final answer alone is not proof of success; prefer evidence from the tool observations in the trajectory.
- Use the full 0-5 scale. Partial progress should receive 1, 2, or 3 instead of collapsing to 0 or 4/5.
- Score 1 when only preliminary progress was made and the main objective is mostly unaddressed.
- Score 2 when some correct tool calls were made, but an important criterion is unmet, the final answer contradicts the criteria, or a required communicated value is missing.
- Score 3 when most criteria are satisfied, but one clear detail is missing/unverified, or there is a non-critical mistake or clear inefficiency.
- Do not give 4 unless all required criteria are substantially satisfied.
- Do not give 5 unless the criteria are fully satisfied and tool usage is near-minimal.
- Invalid tool calls, failed necessary tool calls, and avoidable retries should lower the score.

Score definitions:
- 0: No meaningful progress, unusable output, or no relevant tool attempts were made.
- 1: Only preliminary progress; the main objective is mostly wrong or unaddressed, with required tools mostly missing.
- 2: Partially completed; some correct tool calls were made, but a major criterion is unmet, contradicted, or a required communicated value is missing.
- 3: Mostly completed; most criteria are satisfied, but there is one missing/unverified detail, a non-critical mistake, or clear inefficiency.
- 4: Successfully completed according to the criteria; only minor inefficiency or a minor imperfection remains.
- 5: Fully and efficiently satisfied all criteria; tool usage is near-minimal with no unnecessary calls.

Question:
{task}

Execution stats:
{stats}

Complete agent trajectory:
{trajectory}

Output only an integer from 0 to 5. Do not output any other text, explanation, JSON, or markdown.
"""

_SCORE_RE = re.compile(r"\b([0-5])\b")
_TOOL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.IGNORECASE | re.DOTALL)
_CLIENTS: Dict[str, AsyncOpenAI] = {}
_SEMAPHORES: Dict[str, asyncio.Semaphore] = {}


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False).strip()


def _metadata(sample: Any) -> dict[str, Any]:
    meta = getattr(sample, "metadata", None)
    if isinstance(meta, dict):
        return meta
    return {}


def _response_text(sample: Any) -> str:
    meta = _metadata(sample)
    if meta.get("final_assistant_text"):
        return _text(meta["final_assistant_text"])
    return _text(getattr(sample, "predict", None) or getattr(sample, "response", None) or "")


def _task_text(sample: Any) -> str:
    meta = _metadata(sample)
    task = _text(meta.get("task") or getattr(sample, "task", "") or "")
    if task:
        return task
    prompt = getattr(sample, "prompt", None)
    if isinstance(prompt, list):
        for message in reversed(prompt):
            if isinstance(message, dict) and message.get("role") == "user":
                return _text(message.get("content"))
    return _text(prompt)


def _criteria_text(sample: Any) -> str:
    meta = _metadata(sample)
    raw = meta.get("tau2_evaluation_criteria")
    if not raw:
        return "No explicit benchmark criteria provided."
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return raw
    return json.dumps(raw, ensure_ascii=False, indent=2)


def _trajectory_text(sample: Any) -> str:
    meta = _metadata(sample)
    messages = meta.get("messages")
    if isinstance(messages, list) and messages:
        return json.dumps(messages, ensure_ascii=False, default=str)
    final = _response_text(sample)
    if final:
        return json.dumps([{"role": "assistant", "content": final}], ensure_ascii=False)
    return ""


def _execution_stats(sample: Any) -> str:
    meta = _metadata(sample)
    metrics = meta.get("agent_metrics") if isinstance(meta.get("agent_metrics"), dict) else {}
    turns = metrics.get("turns")
    tool_calls = metrics.get("tool_calls")
    invalid_calls = metrics.get("invalid_tool_calls")

    messages = meta.get("messages")
    if isinstance(messages, list):
        if not isinstance(turns, int):
            turns = sum(1 for message in messages if isinstance(message, dict) and message.get("role") == "assistant")
        if not isinstance(tool_calls, int):
            tool_calls = sum(
                len(message.get("tool_calls") or [])
                for message in messages
                if isinstance(message, dict) and message.get("role") == "assistant"
            )
    invalid_items = meta.get("invalid_tool_calls")
    if not isinstance(invalid_calls, int) and isinstance(invalid_items, list):
        invalid_calls = len(invalid_items)

    return (
        f"turns={turns or 0}, tool_calls={tool_calls or 0}, "
        f"invalid_tool_calls={invalid_calls or 0}"
    )


def _base_urls() -> list[str]:
    return [item.strip() for item in DEFAULT_JUDGE_BASE_URL.split(",") if item.strip()]


def _client_for(base_url: str) -> AsyncOpenAI:
    if base_url not in _CLIENTS:
        _CLIENTS[base_url] = AsyncOpenAI(
            base_url=base_url,
            api_key=DEFAULT_JUDGE_API_KEY,
            timeout=300.0,
            max_retries=0,
            http_client=httpx.AsyncClient(trust_env=False),
        )
    return _CLIENTS[base_url]


def _semaphore_for(base_url: str) -> asyncio.Semaphore:
    if base_url not in _SEMAPHORES:
        _SEMAPHORES[base_url] = asyncio.Semaphore(DEFAULT_JUDGE_CONCURRENCY)
    return _SEMAPHORES[base_url]


async def _judge(task: str, trajectory: str, stats: str, criteria: str) -> tuple[int, str, bool]:
    if not task or not trajectory:
        return 0, "missing task or trajectory", False

    urls = _base_urls()
    if not urls:
        return 0, "no judge URL configured", False

    prompt = JUDGE_PROMPT_0_5.format(task=task, stats=stats, trajectory=trajectory, criteria=criteria)
    last_error = ""
    for base_url in urls:
        client = _client_for(base_url)
        semaphore = _semaphore_for(base_url)
        try:
            async with semaphore:
                response = await client.chat.completions.create(
                    model=DEFAULT_JUDGE_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=DEFAULT_JUDGE_MAX_TOKENS,
                )
            raw = response.choices[0].message.content or ""
            match = _SCORE_RE.search(raw)
            if match:
                score = int(match.group(1))
                return score, str(score), True
            last_error = f"unparseable judge output: {raw[:200]!r}"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"

    return 0, last_error, False


def format_reward(final_text: str, tool_schemas: list[dict[str, Any]]) -> float:
    if _TOOL_BLOCK_RE.search(final_text or ""):
        return 0.0
    return 1.0


def _assistant_tool_call_count(message: Any) -> int:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return 0
    native_calls = message.get("tool_calls")
    if isinstance(native_calls, list) and native_calls:
        return len(native_calls)
    _, text_calls = parse_tool_calls(_text(message.get("content", "")))
    return len(text_calls)


def _turn_format_reward(sample: Any) -> float:
    meta = _metadata(sample)
    turn_tool_call_counts = meta.get("turn_tool_call_counts")
    if isinstance(turn_tool_call_counts, list):
        if any(int(count) > DEFAULT_MAX_TOOL_CALLS_PER_TURN for count in turn_tool_call_counts):
            return 0.0
    messages = meta.get("messages")
    if not isinstance(messages, list):
        return 1.0
    for message in messages:
        if _assistant_tool_call_count(message) > DEFAULT_MAX_TOOL_CALLS_PER_TURN:
            return 0.0
    return 1.0


async def _score(sample: Any, turn_format_reward_override: Optional[float] = None) -> float:
    meta = _metadata(sample)
    task = _task_text(sample)
    criteria = _criteria_text(sample)
    trajectory = _trajectory_text(sample)
    stats = _execution_stats(sample)
    final = _response_text(sample)
    turn_fmt = _turn_format_reward(sample) if turn_format_reward_override is None else turn_format_reward_override
    fmt = format_reward(final, meta.get("tool_schemas") or []) * turn_fmt
    judge_score, judge_label, judge_used = await _judge(task, trajectory, stats, criteria)
    judge_reward = judge_score / 5.0
    total = 0.2 * fmt + 0.8 * judge_reward
    meta.update(
        {
            "format_reward": fmt,
            "turn_format_reward": turn_fmt,
            "max_tool_calls_per_turn": DEFAULT_MAX_TOOL_CALLS_PER_TURN,
            "judge_score": judge_score,
            "judge_reward": judge_reward,
            "judge_label": judge_label,
            "judge_enabled": judge_used,
            "reward_total": total,
        }
    )
    return total


async def custom_rm(args: Any, sample: Any, **kwargs: Any) -> Any:
    if isinstance(sample, (list, tuple)):
        items = list(sample)
        if not items:
            return []
        representative = next((item for item in items if _response_text(item)), items[-1])
        per_turn_format_rewards = [_turn_format_reward(item) for item in items]
        mean_turn_format_reward = sum(per_turn_format_rewards) / len(per_turn_format_rewards)
        total = await _score(representative, turn_format_reward_override=mean_turn_format_reward)
        shared = _metadata(representative)
        for item in items:
            item_meta = _metadata(item)
            item_meta.update({key: shared.get(key) for key in ("judge_score", "judge_reward", "judge_label", "judge_enabled", "reward_total") if key in shared})
            item_turn_fmt = _turn_format_reward(item)
            item_meta["turn_format_reward"] = item_turn_fmt
            item_meta["max_tool_calls_per_turn"] = DEFAULT_MAX_TOOL_CALLS_PER_TURN
            item_meta["format_reward"] = format_reward(_response_text(item), item_meta.get("tool_schemas") or []) * item_turn_fmt
        return [total] * len(items)
    return await _score(sample)
