#!/usr/bin/env python3
"""Attach teacher-judge scores to sampled simulation-SFT trajectories.

Simulation SFT keeps trajectories whose judge score is at least 3 on a 0-5
scale. This script reuses the AWM reward judge in ``awm_rl.reward`` so the
scoring prompt, the 0-5 rubric and the 0.8 judge / 0.2 format weighting match
simulation RL. Point the judge service at the teacher policy to reproduce the
paper setting.

Judge endpoints, model name and credentials are module level globals with
non-routable placeholder defaults; override them with the matching environment
variable or CLI flag before running.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SIM_RL_ROOT = SCRIPT_DIR.parent / "sim_rl"
if str(SIM_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_RL_ROOT))

DEFAULT_INPUT = SCRIPT_DIR / "outputs" / "trajectories" / "trajectories.jsonl"
DEFAULT_JUDGE_BASE_URL = os.environ.get("WM_JUDGE_BASE_URL", "http://<JUDGE_HOST>:<JUDGE_PORT>/v1")
DEFAULT_JUDGE_MODEL = os.environ.get("WM_JUDGE_MODEL", "DeepSeek-V4-Pro")
DEFAULT_JUDGE_API_KEY = os.environ.get("WM_JUDGE_API_KEY", "EMPTY")
DEFAULT_JUDGE_MAX_TOKENS = int(os.environ.get("WM_JUDGE_MAX_TOKENS", "32"))
DEFAULT_JUDGE_CONCURRENCY = int(os.environ.get("WM_JUDGE_CONCURRENCY", "128"))


class _Sample:
    """Minimal sample object accepted by ``awm_rl.reward``."""

    def __init__(self, record: dict[str, Any]):
        self.metadata = {
            "task": record.get("question") or record.get("task") or "",
            "messages": record.get("messages") or [],
            "agent_metrics": record.get("agent_metrics") or {},
            "invalid_tool_calls": record.get("invalid_tool_calls") or [],
            "turn_tool_call_counts": record.get("turn_tool_call_counts") or [],
            "final_assistant_text": record.get("final_answer") or "",
            "tool_schemas": record.get("tool_schemas") or [],
            "tau2_evaluation_criteria": record.get("tau2_evaluation_criteria"),
        }
        self.prompt = None
        self.predict = None
        self.response = None
        self.task = self.metadata["task"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None, help="Defaults to overwriting --input.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--judge-base-url", default=DEFAULT_JUDGE_BASE_URL)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-api-key", default=DEFAULT_JUDGE_API_KEY)
    parser.add_argument("--judge-max-tokens", type=int, default=DEFAULT_JUDGE_MAX_TOKENS)
    parser.add_argument("--judge-concurrency", type=int, default=DEFAULT_JUDGE_CONCURRENCY)
    parser.add_argument(
        "--update-attempt-files",
        action="store_true",
        help="Also rewrite the per-attempt JSON files under <input dir>/trajectories/.",
    )
    return parser.parse_args()


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for index, line in enumerate(source):
            if limit is not None and index >= limit:
                break
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


async def score_all(records: list[dict[str, Any]], reward: Any) -> None:
    pending = asyncio.Semaphore(max(1, reward.DEFAULT_JUDGE_CONCURRENCY))

    async def score_one(record: dict[str, Any]) -> None:
        async with pending:
            sample = _Sample(record)
            total = await reward._score(sample)  # noqa: SLF001 - shared judge entry point
        meta = sample.metadata
        record.update(
            {
                "judge_score": meta.get("judge_score"),
                "judge_label": meta.get("judge_label"),
                "judge_reward": meta.get("judge_reward"),
                "judge_used": meta.get("judge_enabled"),
                "judge_model": reward.DEFAULT_JUDGE_MODEL,
                "judge_base_url": reward.DEFAULT_JUDGE_BASE_URL,
                "format_reward": meta.get("format_reward"),
                "turn_format_reward": meta.get("turn_format_reward"),
                "total_reward": total,
            }
        )

    await asyncio.gather(*(score_one(record) for record in records))


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"trajectory file not found: {args.input}")

    # awm_rl.reward reads its judge configuration from the environment at import time.
    os.environ["WM_JUDGE_BASE_URL"] = args.judge_base_url
    os.environ["WM_JUDGE_MODEL"] = args.judge_model
    os.environ["WM_JUDGE_API_KEY"] = args.judge_api_key
    os.environ["WM_JUDGE_MAX_TOKENS"] = str(args.judge_max_tokens)
    os.environ["WM_JUDGE_CONCURRENCY"] = str(args.judge_concurrency)

    import awm_rl.reward as reward  # noqa: E402

    records = read_jsonl(args.input, args.limit)
    if not records:
        raise SystemExit(f"no trajectories found in {args.input}")

    asyncio.run(score_all(records, reward))

    output = args.output or args.input
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as sink:
        for record in records:
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")

    updated_files = 0
    if args.update_attempt_files:
        for record in records:
            task_id = str(record.get("task_id") or "")
            attempt = int(record.get("attempt") or 0)
            if not task_id or attempt <= 0:
                continue
            attempt_path = args.input.parent / "trajectories" / task_id / f"attempt-{attempt:03d}.json"
            if attempt_path.exists():
                attempt_path.write_text(
                    json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                updated_files += 1

    scored = sum(1 for record in records if record.get("judge_score") is not None)
    kept = sum(1 for record in records if (record.get("judge_score") or 0) >= 3)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(output),
                "records": len(records),
                "scored": scored,
                "judge_score_at_least_3": kept,
                "attempt_files_updated": updated_files,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
