#!/usr/bin/env python3
"""Small AWM preflight check used by the simulation-RL launcher.

It validates prepared JSONL, dynamic tool-domain resolution, package imports,
and optional GPU access.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--cpt-model", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--judge-url", type=str, default="")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--skip-services", action="store_true")
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    args = parse_args()
    train_path = args.train_file or (args.prepared_dir / "train.jsonl")
    val_path = args.prepared_dir / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        print(f"prepared data missing: {args.prepared_dir}", flush=True)
        return 1
    train_rows = _read_jsonl(train_path)
    val_rows = _read_jsonl(val_path)
    if not train_rows or not val_rows:
        print("prepared train/val data is empty", flush=True)
        return 1
    if not (args.cpt_model / "config.json").exists():
        print(f"cpt model missing config.json: {args.cpt_model}", flush=True)
        return 1
    if args.require_gpu:
        try:
            import torch

            if not torch.cuda.is_available():
                print("GPU requested but torch.cuda.is_available() is false", flush=True)
                return 1
        except Exception as exc:  # noqa: BLE001
            print(f"failed GPU check: {exc}", flush=True)
            return 1

    os.environ.setdefault("AWM_DATA_DIR", str(args.project_root / "datasets" / "awm"))
    from awm_rl.tool_catalog import resolve_tool_schemas
    from awm_rl.prompts import agent_system_prompt, world_system_prompt

    missing_train_scenarios = []
    train_tool_counts = []
    for scenario, rows in _group_by_scenario(train_rows).items():
        sample = rows[0].get("metadata", {})
        tools = resolve_tool_schemas(sample)
        train_tool_counts.append(len(tools))
        if not tools:
            missing_train_scenarios.append(scenario)

    empty_val_records = []
    val_tool_counts = []
    for row in val_rows:
        sample = row.get("metadata", {})
        tools = resolve_tool_schemas(sample)
        val_tool_counts.append(len(tools))
        if not tools:
            empty_val_records.append(sample.get("scenario") or "unknown")

    if missing_train_scenarios:
        print(f"train scenarios with no resolved tools: {missing_train_scenarios[:20]}", flush=True)
        return 1
    if not train_tool_counts:
        print("no train tool domains could be resolved", flush=True)
        return 1

    first_tools = resolve_tool_schemas(train_rows[0].get("metadata", {}))
    agent_system_prompt(first_tools)
    world_system_prompt(first_tools)
    print(
        "AWM preflight OK: "
        f"train={len(train_rows)} val={len(val_rows)} "
        f"train_scenarios={len(train_tool_counts)} val_records={len(val_tool_counts)} "
        f"train_tools[min={min(train_tool_counts)},max={max(train_tool_counts)},mean={sum(train_tool_counts) / len(train_tool_counts):.1f}] "
        f"val_empty_tool_records={len(empty_val_records)}",
        flush=True,
    )
    return 0


def _group_by_scenario(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        scenario = str(meta.get("scenario") or "unknown")
        groups.setdefault(scenario, []).append(row)
    return groups


if __name__ == "__main__":
    raise SystemExit(main())
