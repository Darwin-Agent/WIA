"""Dynamic AWM tool-domain registry.

The registry is built from AWM's ``gen_spec.jsonl`` file.  Each scenario is one
environment and its API specification becomes a per-environment tool domain.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


def normalize_name(value: Any) -> str:
    return re.sub(r"[^0-9a-zA-Z_.-]+", "_", str(value or "")).strip("_")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _schema_type(value: Any) -> str:
    if not isinstance(value, dict):
        return "string"
    raw = str(value.get("type") or value.get("schema_type") or "string").lower()
    if raw in {"integer", "int"}:
        return "integer"
    if raw in {"number", "float", "double"}:
        return "number"
    if raw == "boolean":
        return "boolean"
    if raw == "array":
        return "array"
    if raw == "object":
        return "object"
    return "string"


def _property_schema(param: dict[str, Any]) -> dict[str, Any]:
    prop: dict[str, Any] = {
        "type": _schema_type(param),
    }
    for key in ("description", "example", "enum", "default"):
        if param.get(key) is not None:
            prop[key] = param[key]
    if "items" in param:
        prop["items"] = {"type": _schema_type(param["items"])}
    return prop


def api_spec_to_tools(api_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert one AWM api_spec record to OpenAI-compatible tool schemas."""
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for group in api_spec.get("api_groups", []) or []:
        for endpoint in group.get("endpoints", []) or []:
            op_id = str(endpoint.get("operation_id") or "").strip()
            if not op_id:
                method = str(endpoint.get("method") or "call").lower()
                path = str(endpoint.get("path") or "endpoint")
                op_id = normalize_name(f"{method}_{path}")
            if op_id in seen:
                continue
            seen.add(op_id)
            summary = str(endpoint.get("summary") or endpoint.get("description") or op_id)
            description = str(endpoint.get("description") or summary)
            params = endpoint.get("request_params") or endpoint.get("parameters") or endpoint.get("params") or {}
            properties: dict[str, Any] = {}
            required: list[str] = []
            if isinstance(params, dict):
                for name, spec in params.items():
                    if not isinstance(spec, dict):
                        spec = {"type": "string"}
                    properties[str(name)] = _property_schema(spec)
                    if str(spec.get("required") or "").lower() == "true":
                        required.append(str(name))
            elif isinstance(params, list):
                for spec in params:
                    if not isinstance(spec, dict):
                        continue
                    name = str(spec.get("name") or spec.get("param_name") or "")
                    if not name:
                        continue
                    properties[name] = _property_schema(spec)
                    if str(spec.get("required") or "").lower() == "true":
                        required.append(name)
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": op_id,
                        "description": description,
                        "parameters": {
                            "type": "object",
                            "properties": properties,
                            "required": required,
                        },
                    },
                }
            )
    return tools


def load_tool_catalog(spec_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Return {scenario: [tool_schema, ...]} from gen_spec.jsonl."""
    catalog: dict[str, list[dict[str, Any]]] = {}
    for row in load_jsonl(spec_path):
        scenario = str(row.get("scenario") or "").strip()
        api_spec = row.get("api_spec") or {}
        if not scenario:
            continue
        catalog[scenario] = api_spec_to_tools(api_spec)
    return catalog


@lru_cache(maxsize=128)
def _load_tool_catalog_cached(spec_path: str) -> dict[str, list[dict[str, Any]]]:
    return load_tool_catalog(spec_path)


def default_data_dir() -> Path:
    """Resolve the self-contained AWM dataset directory."""
    env_path = os.environ.get("AWM_DATA_DIR", "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[1] / "datasets" / "awm"


def get_tool_catalog(data_dir: str | Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Load and cache the complete per-scenario tool catalog."""
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    return _load_tool_catalog_cached(str(data_dir / "gen_spec.jsonl"))


def tools_for_scenario(scenario: str, data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    scenario = str(scenario or "").strip()
    if not scenario:
        return []
    return list(get_tool_catalog(data_dir).get(scenario, []))


def light_schema(name: str) -> dict[str, Any]:
    """Build a minimal OpenAI tool schema when only a tool name is available."""
    return {
        "type": "function",
        "function": {
            "name": str(name),
            "description": f"Invoke the {name} tool.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }


def resolve_tool_schemas(metadata: dict[str, Any] | None, data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Resolve the task-local tool domain from rollout metadata."""
    metadata = metadata or {}
    schemas = metadata.get("tool_schemas")
    if isinstance(schemas, list) and schemas and all(isinstance(item, dict) for item in schemas):
        return [dict(item) for item in schemas]

    scenario = str(metadata.get("scenario") or "").strip()
    if scenario:
        resolved = tools_for_scenario(scenario, data_dir=data_dir)
        if resolved:
            return resolved

    tool_domain = metadata.get("tool_domain") or metadata.get("tool_names") or []
    if isinstance(tool_domain, str):
        tool_domain = [item.strip() for item in tool_domain.split(",") if item.strip()]
    if isinstance(tool_domain, (list, tuple)):
        return [light_schema(name) for name in tool_domain if str(name).strip()]
    return []


def tool_names(tools: Iterable[dict[str, Any]]) -> list[str]:
    return [str(t.get("function", {}).get("name") or "") for t in tools if t.get("function")]
