"""Prepared AWM JSONL loading utilities.

The preparation step writes prompt/label/metadata records. Prompts are kept as
structured message lists so the agentic session server can preserve role and
tool boundaries; no chat-template flattening happens here.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AWMRLRecord:
    label: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    prompt: Any = None


def read_jsonl(path: str | Path, limit: Optional[int] = None) -> Iterator[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with path.open("r", encoding="utf-8") as source:
        for line_index, line in enumerate(source):
            if limit is not None and line_index >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping invalid JSON at %s:%d: %s", path, line_index, exc)


def _metadata_for(record: Dict[str, Any]) -> Dict[str, Any]:
    explicit = record.get("metadata")
    if isinstance(explicit, dict):
        return dict(explicit)
    task = str(record.get("task") or "")
    return {
        "task": task,
        "scenario": str(record.get("scenario") or ""),
        "task_id": record.get("task_id"),
        "tool_domain": record.get("tool_domain") or [],
        "domain": "awm_mcp",
    }


def parse_awm_record(record: Dict[str, Any]) -> Optional[AWMRLRecord]:
    if not isinstance(record, dict):
        return None
    prompt = record.get("prompt")
    label = str(record.get("label", "") or "")
    if not label:
        return None
    if isinstance(prompt, list):
        if not all(isinstance(message, dict) for message in prompt):
            return None
    elif isinstance(prompt, str):
        if not prompt.strip():
            return None
    else:
        return None
    return AWMRLRecord(label=label, metadata=_metadata_for(record), prompt=prompt)


class AWMRLDataLoader:
    """Iterate prepared AWM records as ``prompt/label/metadata`` dicts."""

    def __init__(self, input_path: str | Path, limit: Optional[int] = None):
        self.input_path = Path(input_path)
        self.limit = limit

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return self.iter_samples()

    def iter_samples(self) -> Iterator[Dict[str, Any]]:
        for record in read_jsonl(self.input_path, self.limit):
            parsed = parse_awm_record(record)
            if parsed is None:
                continue
            yield {
                "prompt": parsed.prompt,
                "label": parsed.label,
                "metadata": parsed.metadata,
            }


def build_awm_item(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    parsed = parse_awm_record(record)
    if parsed is None:
        return None
    return {"prompt": parsed.prompt, "label": parsed.label, "metadata": parsed.metadata}
