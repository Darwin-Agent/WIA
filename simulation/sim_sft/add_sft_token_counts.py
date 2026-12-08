#!/usr/bin/env python3
"""Attach per-trajectory token counts to an agentic SFT JSONL.

Tokenization uses the local Qwen3.5-4B policy checkpoint. For each record this
script:

* renders ``messages`` with the checkpoint chat template
  (``add_generation_prompt=False``)
* adds a top-level ``token_count`` field
* records tokenizer and counting mode in ``metadata``
* writes a compact summary JSON with min/mean/median/percentiles and
  context-window overflow buckets
* optionally writes a length-filtered copy that drops the longest
  ``--drop-longest-percent`` percent of records
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, List

from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = Path(
    os.environ.get(
        "SIM_SFT_MESSAGES_FILE",
        str(SCRIPT_DIR / "outputs" / "sim_sft_agent_messages.jsonl"),
    )
)
DEFAULT_MODEL = Path(
    os.environ.get("POLICY_TOKENIZER_PATH", "<PATH_TO_QWEN35_4B_CHECKPOINT>")
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Enriched JSONL output path. Defaults to overwriting --input atomically.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Summary JSON output path. Defaults to '<output>.token_stats_summary.json'.",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--add-generation-prompt", action="store_true")
    parser.add_argument(
        "--drop-longest-percent",
        type=float,
        default=0.0,
        help="Write a filtered copy without the longest N percent of records (0 disables).",
    )
    parser.add_argument(
        "--filtered-output",
        type=Path,
        default=None,
        help="Filtered JSONL path. Defaults to '<output>_p99_filtered.jsonl'.",
    )
    return parser.parse_args()


def read_jsonl(path: Path, limit: int | None = None):
    with path.open("r", encoding="utf-8") as source:
        for index, line in enumerate(source):
            if limit is not None and index >= limit:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def quantiles(values: List[int], ps: List[float]) -> dict[str, float]:
    ordered = sorted(values)
    result: dict[str, float] = {}
    for p in ps:
        if not ordered:
            result[str(p)] = 0.0
            continue
        rank = (len(ordered) - 1) * p
        lower = int(rank)
        upper = min(lower + 1, len(ordered) - 1)
        weight = rank - lower
        result[str(p)] = ordered[lower] * (1.0 - weight) + ordered[upper] * weight
    return result


def build_summary(counts: List[int], model_name: str, mode: str) -> dict[str, Any]:
    buckets = {
        "gt_32768": sum(1 for value in counts if value > 32768),
        "gt_65536": sum(1 for value in counts if value > 65536),
        "gt_131072": sum(1 for value in counts if value > 131072),
        "gt_262144": sum(1 for value in counts if value > 262144),
    }
    ps = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    return {
        "record_count": len(counts),
        "tokenizer": model_name,
        "token_count_mode": mode,
        "min": min(counts) if counts else 0,
        "max": max(counts) if counts else 0,
        "mean": statistics.fmean(counts) if counts else 0.0,
        "median": statistics.median(counts) if counts else 0.0,
        "quantiles": quantiles(counts, ps),
        "overflow_buckets": buckets,
    }


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")
    if not args.model.exists():
        raise SystemExit(f"Tokenizer model not found: {args.model}")

    output = args.output or args.input
    summary_path = args.summary
    if summary_path is None:
        summary_path = output.with_name(output.name + ".token_stats_summary.json")

    print(f"Loading tokenizer from {args.model}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
    model_name = str(args.model)
    mode = (
        "qwen3_5_chat_template_add_generation_prompt"
        if args.add_generation_prompt
        else "qwen3_5_chat_template_full_sequence"
    )

    counts: List[int] = []
    written = 0
    skipped = 0

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp", dir=str(output.parent))
    os.close(fd)
    tmp_output = Path(tmp_path)

    try:
        with tmp_output.open("w", encoding="utf-8") as sink:
            for record in read_jsonl(args.input, args.limit):
                messages = record.get("messages")
                if not isinstance(messages, list) or not messages:
                    skipped += 1
                    continue
                try:
                    rendered = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=args.add_generation_prompt,
                    )
                    token_count = len(tokenizer.encode(rendered, add_special_tokens=False))
                except Exception as exc:
                    print(f"skip record {record.get('sample_id', written + skipped)}: {exc}", file=sys.stderr)
                    skipped += 1
                    continue

                metadata = record.setdefault("metadata", {})
                if not isinstance(metadata, dict):
                    metadata = {}
                    record["metadata"] = metadata
                metadata["tokenizer"] = model_name
                metadata["token_count_mode"] = mode
                metadata["rendered_char_count"] = len(rendered)
                metadata["num_messages"] = len(messages)
                record["token_count"] = token_count

                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts.append(token_count)
                written += 1
                if written % 1000 == 0:
                    print(f"processed={written} skipped={skipped}", file=sys.stderr, flush=True)

        os.replace(tmp_output, output)
        tmp_output = None
    finally:
        if tmp_output is not None and tmp_output.exists():
            tmp_output.unlink()

    summary = build_summary(counts, model_name, mode)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {written} enriched records to {output}", file=sys.stderr)
    print(f"Skipped {skipped} records", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False, indent=2), file=sys.stderr)

    if args.drop_longest_percent > 0:
        keep_quantile = 1.0 - args.drop_longest_percent / 100.0
        threshold = quantiles(counts, [keep_quantile])[str(keep_quantile)]
        filtered_output = args.filtered_output or output.with_name(
            output.stem + "_p99_filtered" + output.suffix
        )
        kept = 0
        with filtered_output.open("w", encoding="utf-8") as sink:
            for record in read_jsonl(output):
                if int(record.get("token_count") or 0) <= threshold:
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                    kept += 1
        print(
            json.dumps(
                {
                    "filtered_output": str(filtered_output),
                    "drop_longest_percent": args.drop_longest_percent,
                    "token_threshold": threshold,
                    "kept": kept,
                    "dropped": written - kept,
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
