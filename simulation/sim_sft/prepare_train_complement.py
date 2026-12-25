#!/usr/bin/env python3
"""Build the train.jsonl complement not present in train_tools_lt30.jsonl."""
from __future__ import annotations

import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SIM_RL_ROOT = SCRIPT_DIR.parent / "sim_rl"
PREPARED_ROOT = SIM_RL_ROOT / "prepared_awm"
TRAIN_PATH = PREPARED_ROOT / "train.jsonl"
LT30_PATH = PREPARED_ROOT / "train_tools_lt30.jsonl"
OUTPUT_PATH = SCRIPT_DIR / "outputs" / "train_complement.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def record_key(record: dict) -> tuple:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return (metadata.get("scenario"), metadata.get("task_id"))


def main() -> int:
    train = read_jsonl(TRAIN_PATH)
    lt30 = read_jsonl(LT30_PATH)
    lt30_keys = {record_key(record) for record in lt30}
    complement = [record for record in train if record_key(record) not in lt30_keys]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output:
        for record in complement:
            output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(
        json.dumps(
            {
                "train": len(train),
                "train_tools_lt30": len(lt30),
                "complement": len(complement),
                "output": str(OUTPUT_PATH),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
