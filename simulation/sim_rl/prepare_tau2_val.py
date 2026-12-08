#!/usr/bin/env python3
"""Build an AWMRL-compatible validation set from tau2-bench-verified tasks.

This intentionally reads tau2 JSON files directly so this package does not need
the full tau2 Python runtime to prepare eval data. Tool schemas are inferred
from each task's gold evaluation actions, which keeps the eval prompt small and
task-local.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from awm_rl.prompts import agent_system_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tau2-root",
        type=Path,
        default=Path(os.environ.get("TAU2_ROOT", "<PATH_TO_TAU2_BENCH_VERIFIED>")),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "prepared_awm" / "val.jsonl",
    )
    parser.add_argument("--split", type=str, default="base")
    parser.add_argument("--domains", type=str, default="airline,retail,telecom")
    parser.add_argument("--max-tasks-per-domain", type=int, default=None)
    return parser.parse_args()


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def _policy_path(root: Path, domain: str) -> Path:
    if domain == "telecom":
        return root / "data" / "tau2" / "domains" / domain / "main_policy_solo.md"
    return root / "data" / "tau2" / "domains" / domain / "policy.md"


def _json_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _action_schema(action: dict[str, Any], domain: str) -> dict[str, Any]:
    name = str(action.get("name") or "unknown_tool")
    arguments = action.get("arguments") or {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    if isinstance(arguments, dict):
        for key, value in arguments.items():
            properties[str(key)] = {"type": _json_type(value)}
            required.append(str(key))
    info = action.get("info")
    description = str(info).strip() if isinstance(info, str) and info.strip() else f"tau2 {domain} tool: {name}"
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _task_text(task: dict[str, Any], domain: str) -> str:
    if domain == "telecom" and str(task.get("ticket") or "").strip():
        return str(task["ticket"]).strip()

    user_scenario = task.get("user_scenario") or {}
    instructions = user_scenario.get("instructions") or {}
    reason = str(instructions.get("reason_for_call") or "").strip()
    known_info = str(instructions.get("known_info") or "").strip()
    if not reason:
        reason = str(instructions.get("task_instructions") or "").strip()
    if not reason:
        reason = str((task.get("description") or {}).get("purpose") or "").strip()
    if known_info:
        reason = f"{reason}\n\nKnown info:\n{known_info}"
    return reason or str(task.get("id") or "")


def _build_record(
    task: dict[str, Any],
    domain: str,
    task_id: int,
    tool_schemas: list[dict[str, Any]],
    policy_text: str,
) -> dict[str, Any]:
    label = _task_text(task, domain)
    tool_domain = [t["function"]["name"] for t in tool_schemas]
    system = agent_system_prompt(tool_schemas)
    if policy_text:
        system = f"{system}\n\nDomain policy:\n{policy_text.strip()}"
    metadata: dict[str, Any] = {
        "task": label,
        "scenario": f"tau2_{domain}",
        "task_id": task_id,
        "tool_domain": tool_domain,
        "tool_schemas": [dict(tool) for tool in tool_schemas],
        "domain": "tau2_mcp",
        "ground_truth": "",
        "tau2_original_id": str(task.get("id") or ""),
        "tau2_domain": domain,
        "tau2_evaluation_criteria": json.dumps(task.get("evaluation_criteria") or {}, ensure_ascii=False),
    }
    return {
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": label},
        ],
        "label": label,
        "metadata": metadata,
    }


def main() -> int:
    args = parse_args()
    root = args.tau2_root
    domains = [item.strip() for item in args.domains.split(",") if item.strip()]
    records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "split": args.split,
        "domains": domains,
        "domain_counts": {},
        "rows": 0,
        "output": str(args.output),
    }

    for domain in domains:
        domain_root = root / "data" / "tau2" / "domains" / domain
        tasks_path = domain_root / "tasks.json"
        if not tasks_path.exists():
            raise FileNotFoundError(f"tau2 tasks not found: {tasks_path}")
        all_tasks = _read_json(tasks_path)

        selected_ids: set[str] | None = None
        if args.split != "full":
            split_path = domain_root / "split_tasks.json"
            if split_path.exists():
                splits = _read_json(split_path)
                if isinstance(splits, dict) and args.split in splits:
                    selected_ids = {str(item) for item in splits[args.split]}

        policy_text = ""
        policy_path = _policy_path(root, domain)
        if policy_path.exists():
            policy_text = policy_path.read_text(encoding="utf-8")

        count = 0
        for task in all_tasks:
            original_id = str(task.get("id") or "")
            if selected_ids is not None and original_id not in selected_ids:
                continue
            if args.max_tasks_per_domain is not None and count >= args.max_tasks_per_domain:
                break

            criteria = task.get("evaluation_criteria") or {}
            actions = criteria.get("actions") or []
            schemas_by_name: dict[str, dict[str, Any]] = {}
            for action in actions:
                if not isinstance(action, dict):
                    continue
                schema = _action_schema(action, domain)
                schemas_by_name[schema["function"]["name"]] = schema
            tool_schemas = list(schemas_by_name.values())

            records.append(_build_record(task, domain, count, tool_schemas, policy_text))
            count += 1

        summary["domain_counts"][domain] = count

    summary["rows"] = len(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as sink:
        for record in records:
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary_path = args.output.with_name("tau2_val_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
