"""Write AWM rollout and world-model observation JSONL files."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from miles.utils.types import Sample


def _output_dir(args: Any) -> Path:
    override = os.environ.get("AGENTIC_RL_ROLLOUT_OUTPUT_DIR", "").strip()
    if not override:
        override = os.environ.get("WM_ROLLOUT_OUTPUT_DIR", "").strip()
    if override:
        return Path(override)
    save_dir = getattr(args, "save", None)
    if save_dir:
        return Path(save_dir) / "rollout_jsonl"
    return Path.cwd() / "rollout_jsonl"


def _iter_samples(samples: Any):
    if samples is None:
        return
    for item in samples:
        if isinstance(item, (list, tuple)):
            yield from _iter_samples(item)
        else:
            yield item


def _metadata(sample: Sample) -> dict[str, Any]:
    meta = getattr(sample, "metadata", None)
    return meta if isinstance(meta, dict) else {}


def _sample_key(sample: Sample):
    meta = _metadata(sample)
    return (getattr(sample, "index", None), meta.get("scenario"), meta.get("task_id"))


def _sample_score(sample: Sample) -> int:
    meta = _metadata(sample)
    score = 0
    messages = meta.get("messages")
    if isinstance(messages, list):
        score += len(messages)
    calls = meta.get("world_model_calls")
    if isinstance(calls, list):
        score += len(calls)
    if meta.get("final_answer") or meta.get("final_assistant_text") or getattr(sample, "response", None):
        score += 1
    return score


def _dedupe_samples(samples: Any) -> list[Sample]:
    best: dict[tuple[Any, Any, Any], tuple[Sample, int]] = {}
    for sample in _iter_samples(samples):
        key = _sample_key(sample)
        score = _sample_score(sample)
        current = best.get(key)
        if current is None or score > current[1]:
            best[key] = (sample, score)
    return [sample for sample, _ in best.values()]


def _status_value(sample: Sample):
    status = getattr(sample, "status", None)
    return getattr(status, "value", status)


def _json_default(value: Any):
    status = getattr(value, "value", None)
    if status is not None:
        return status
    return str(value)


def sample_to_record(sample: Sample, rollout_id: Any, evaluation: bool) -> dict[str, Any]:
    meta = _metadata(sample)
    ground_truth = meta.get("ground_truth") or getattr(sample, "label", "") or ""
    final_answer = meta.get("final_answer") or meta.get("final_assistant_text") or getattr(sample, "response", "") or ""
    messages = meta.get("messages")
    if not isinstance(messages, list):
        messages = getattr(sample, "prompt", []) if isinstance(getattr(sample, "prompt", None), list) else []
    return {
        "rollout_id": rollout_id,
        "message": messages,
        "reward": getattr(sample, "reward", None),
        "final_answer": final_answer,
        "ground_truth": ground_truth,
        "metadata": meta,
    }


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as sink:
        for record in records:
            sink.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")


def write_training_samples(samples: Any, args: Any, rollout_id: Any) -> Path:
    records = [sample_to_record(sample, rollout_id, evaluation=False) for sample in _dedupe_samples(samples)]
    path = _output_dir(args) / f"rollout_{int(rollout_id):09d}.jsonl"
    _write_jsonl(records, path)
    return path


def write_eval_samples(samples: Any, args: Any, rollout_id: Any, dataset_name: str) -> Path:
    records = [sample_to_record(sample, rollout_id, evaluation=True) for sample in _dedupe_samples(samples)]
    safe_dataset = dataset_name.replace("/", "_")
    path = _output_dir(args) / f"eval_{safe_dataset}_{int(rollout_id):09d}.jsonl"
    _write_jsonl(records, path)
    return path


def _world_model_call_record(sample: Sample, rollout_id: Any, call: dict[str, Any]) -> dict[str, Any]:
    meta = _metadata(sample)
    ground_truth = meta.get("ground_truth") or getattr(sample, "label", "") or ""
    final_answer = meta.get("final_answer") or meta.get("final_assistant_text") or getattr(sample, "response", "") or ""
    return {
        "rollout_id": rollout_id,
        "message": {
            "turn": call.get("turn"),
            "call_index": call.get("call_index"),
            "content": call.get("message") or call.get("observation") or call.get("raw_output") or "",
        },
        "reward": getattr(sample, "reward", None),
        "final_answer": final_answer,
        "ground_truth": ground_truth,
        "metadata": meta,
    }


def write_world_model_samples(samples: Any, args: Any, rollout_id: Any, evaluation: bool = False) -> Path:
    records: list[dict[str, Any]] = []
    source_samples = _dedupe_samples(samples)
    seen_calls: set[tuple[Any, Any, Any, Any]] = set()
    for sample in source_samples:
        meta = _metadata(sample)
        calls = meta.get("world_model_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            call_key = (
                getattr(sample, "index", None),
                meta.get("scenario"),
                meta.get("task_id"),
                call.get("turn"),
                call.get("call_index"),
            )
            if call_key in seen_calls:
                continue
            seen_calls.add(call_key)
            records.append(_world_model_call_record(sample, rollout_id, call))
    path = _output_dir(args) / f"world_rollout_{int(rollout_id):09d}.jsonl"
    _write_jsonl(records, path)
    return path
