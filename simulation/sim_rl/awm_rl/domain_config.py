"""Load the self-contained AWM domain configuration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
_CONFIG_PATH = _ROOT / "domain_config.json"


def _load() -> dict[str, Any]:
    if not _CONFIG_PATH.exists():
        return {"domain": "awm_mcp"}
    with _CONFIG_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {"domain": "awm_mcp"}


DOMAIN_CONFIG: dict[str, Any] = _load()
