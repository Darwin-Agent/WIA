#!/usr/bin/env python3
"""Prepare AWM train/val task records for agentic RL.

All records keep the task's scenario and the scenario-specific tool schemas so
agent/world prompts can be built dynamically instead of registering all tools.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from awm_rl.data import AWMDataStore, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "datasets" / "awm")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "prepared_awm")
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-envs", type=int, default=None)
    parser.add_argument("--include-tool-schemas", action="store_true")
    parser.add_argument("--include-verifier", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    store = AWMDataStore(args.data_dir)
    train, val = store.split_by_environment(
        args.val_frac,
        args.seed,
        args.limit_envs,
        include_tool_schemas=args.include_tool_schemas,
        include_verifier=args.include_verifier,
    )
    if not train or not val:
        print("AWM train/val split is empty; use --limit-envs >= 2 or verify dataset/tool specs", flush=True)
        return 2
    train_path = args.output_dir / "train.jsonl"
    val_path = args.output_dir / "val.jsonl"
    train_count = write_jsonl(train_path, train)
    val_count = write_jsonl(val_path, val)
    summary = {
        "data_dir": str(args.data_dir),
        "train": str(train_path),
        "val": str(val_path),
        "train_rows": train_count,
        "val_rows": val_count,
        "val_frac": args.val_frac,
        "seed": args.seed,
        "include_tool_schemas": args.include_tool_schemas,
        "include_verifier": args.include_verifier,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
