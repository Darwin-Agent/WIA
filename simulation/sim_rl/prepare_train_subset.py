#!/usr/bin/env python3
"""Select the AWM training subset used by simulation SFT and simulation RL.

The paper restricts the 9,500-task AWM training split to tasks whose per-task
tool domain has fewer than 30 tools, which yields the 2,310-task subset in
``train_tools_lt30.jsonl``. Whole scenarios are kept or dropped together,
because the tool domain is a property of the scenario.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PREPARED_ROOT = Path(
    os.environ.get("AWM_PREPARED_ROOT", str(SCRIPT_DIR / "prepared_awm"))
)
DEFAULT_MAX_TOOLS = int(os.environ.get("SIM_TRAIN_MAX_TOOLS", "30"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, default=DEFAULT_PREPARED_ROOT)
    parser.add_argument("--input", type=Path, default=None, help="Defaults to <prepared-root>/train.jsonl")
    parser.add_argument("--output", type=Path, default=None, help="Defaults to <prepared-root>/train_tools_lt30.jsonl")
    parser.add_argument(
        "--max-tools",
        type=int,
        default=DEFAULT_MAX_TOOLS,
        help="Keep scenarios whose tool domain has fewer than this many tools.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tool_domain_size(record: dict) -> int:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return len(metadata.get("tool_domain") or [])


def main() -> int:
    args = parse_args()
    input_path = args.input or (args.prepared_root / "train.jsonl")
    output_path = args.output or (args.prepared_root / "train_tools_lt30.jsonl")
    if not input_path.exists():
        raise SystemExit(f"prepared train file not found: {input_path}")

    rows = read_jsonl(input_path)
    kept = [row for row in rows if tool_domain_size(row) < args.max_tools]
    scenarios = {
        (row.get("metadata") or {}).get("scenario")
        for row in kept
        if isinstance(row.get("metadata"), dict)
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as sink:
        for row in kept:
            sink.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path),
                "train_rows": len(rows),
                "kept_rows": len(kept),
                "kept_scenarios": len(scenarios),
                "max_tools_exclusive": args.max_tools,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
