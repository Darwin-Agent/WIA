#!/usr/bin/env python3
"""Download required AgentWorldModel-1K JSONL files directly from HuggingFace.

The training path only requires ``gen_tasks.jsonl`` and ``gen_spec.jsonl`` to
split tasks by environment and build dynamic per-scenario tool domains. The
other files are optional for real-environment or verifier-based experiments.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

BASE_URL = "https://huggingface.co/datasets/Snowflake/AgentWorldModel-1K/resolve/main"
ESSENTIAL_FILES = ["gen_tasks.jsonl", "gen_spec.jsonl"]
OPTIONAL_FILES = ["gen_db.jsonl", "gen_envs.jsonl", "gen_sample.jsonl", "gen_verifier.jsonl"]
STRICT_LINE_COUNT = 1000
EXACT_LINE_FILES = set(ESSENTIAL_FILES + OPTIONAL_FILES) - {"gen_verifier.jsonl"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "datasets" / "awm")
    parser.add_argument("--files", nargs="+", default=None, help="Files to download; defaults to essential files")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def line_count(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="ignore") as source:
        for _ in source:
            count += 1
    return count


def has_valid_jsonl(path: Path, limit: int = 2) -> bool:
    count = 0
    with path.open("r", encoding="utf-8", errors="ignore") as source:
        for line in source:
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError:
                return False
            count += 1
            if count >= limit:
                break
    return count > 0


def download_file(filename: str, data_dir: Path, force: bool) -> bool:
    target = data_dir / filename
    if target.exists() and not force:
        if filename in EXACT_LINE_FILES:
            ready = line_count(target) == STRICT_LINE_COUNT
        else:
            ready = has_valid_jsonl(target)
        if ready:
            print(f"[skip] {filename} already exists and passed the line/JSON check")
            return True
        print(f"[redownload] {filename} is incomplete")
    data_dir.mkdir(parents=True, exist_ok=True)
    partial = data_dir / f"{filename}.part"
    partial.unlink(missing_ok=True)
    cmd = [
        "curl",
        "--noproxy",
        "*",
        "-L",
        "--fail",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--http1.1",
        f"{BASE_URL}/{filename}",
        "-o",
        str(partial),
    ]
    print(f"[download] {filename}")
    subprocess.run(cmd, check=True)
    if filename in EXACT_LINE_FILES:
        valid = line_count(partial) == STRICT_LINE_COUNT
    else:
        valid = has_valid_jsonl(partial)
    if not valid:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{filename} did not pass the expected line/JSON check")
    partial.replace(target)
    print(f"[ok] {filename} ({target.stat().st_size} bytes)")
    return True


def main() -> int:
    args = parse_args()
    if args.files:
        files = list(args.files)
    else:
        files = list(ESSENTIAL_FILES)
        if args.include_optional:
            files.extend(OPTIONAL_FILES)
    for filename in files:
        try:
            download_file(filename, args.data_dir, args.force)
        except Exception as exc:
            print(f"[error] {filename}: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
