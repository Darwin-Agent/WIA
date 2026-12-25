"""AWM dataset indexing and task preparation."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

from awm_rl.tool_catalog import load_jsonl, load_tool_catalog
from awm_rl.prompts import agent_system_prompt


class AWMDataStore:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.tasks_path = self.data_dir / "gen_tasks.jsonl"
        self.spec_path = self.data_dir / "gen_spec.jsonl"
        self.envs_path = self.data_dir / "gen_envs.jsonl"
        self.db_path = self.data_dir / "gen_db.jsonl"
        self.sample_path = self.data_dir / "gen_sample.jsonl"
        self.verifier_path = self.data_dir / "gen_verifier.jsonl"
        self.tool_catalog: dict[str, list[dict[str, Any]]] = load_tool_catalog(self.spec_path)
        self._tasks_by_scenario: dict[str, list[dict[str, Any]]] | None = None
        self._verifier_index: dict[tuple[str, int], str] | None = None

    def tasks_by_scenario(self) -> dict[str, list[dict[str, Any]]]:
        if self._tasks_by_scenario is not None:
            return {scenario: [dict(item) for item in items] for scenario, items in self._tasks_by_scenario.items()}
        out: dict[str, list[dict[str, Any]]] = {}
        for row in load_jsonl(self.tasks_path):
            scenario = str(row.get("scenario") or "").strip()
            tasks = row.get("tasks") or []
            if not scenario:
                continue
            for task_id, task in enumerate(tasks):
                out.setdefault(scenario, []).append(
                    {
                        "scenario": scenario,
                        "task_id": task_id,
                        "task": str(task).strip(),
                    }
                )
        self._tasks_by_scenario = {scenario: [dict(item) for item in items] for scenario, items in out.items()}
        return out

    def tools_for(self, scenario: str) -> list[dict[str, Any]]:
        return self.tool_catalog.get(scenario, [])

    def verifier_for(self, scenario: str, task_id: int) -> str:
        if self._verifier_index is None:
            index: dict[tuple[str, int], str] = {}
            for row in load_jsonl(self.verifier_path):
                scenario_key = str(row.get("scenario") or "").strip()
                try:
                    task_key = int(row.get("task_idx") or -1)
                except (TypeError, ValueError):
                    task_key = -1
                verification = row.get("verification") or {}
                index[(scenario_key, task_key)] = str(verification.get("code") or "")
            self._verifier_index = index
        return self._verifier_index.get((scenario, task_id), "")

    def build_record(
        self,
        scenario: str,
        task_id: int,
        task: str,
        include_tool_schemas: bool = False,
        include_verifier: bool = False,
    ) -> dict[str, Any]:
        tools = self.tools_for(scenario)
        system = agent_system_prompt(tools)
        tool_domain = [t.get("function", {}).get("name") for t in tools]
        metadata: dict[str, Any] = {
            "task": task,
            "scenario": scenario,
            "task_id": task_id,
            "tool_domain": [name for name in tool_domain if name],
            "domain": "awm_mcp",
            "ground_truth": "",
        }
        if include_tool_schemas:
            metadata["tool_schemas"] = [dict(tool) for tool in tools]
        if include_verifier:
            metadata["verifier_code"] = self.verifier_for(scenario, task_id)
        return {
            "prompt": [
                {"role": "system", "content": system},
                {"role": "user", "content": task},
            ],
            "label": task,
            "metadata": metadata,
        }

    def all_records(self, include_tool_schemas: bool = False, include_verifier: bool = False) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for scenario, tasks in self.tasks_by_scenario().items():
            if not self.tools_for(scenario):
                continue
            for item in tasks:
                records.append(
                    self.build_record(
                        item["scenario"],
                        item["task_id"],
                        item["task"],
                        include_tool_schemas=include_tool_schemas,
                        include_verifier=include_verifier,
                    )
                )
        return records

    def split_by_environment(
        self,
        val_frac: float = 0.05,
        seed: int = 42,
        limit_envs: int | None = None,
        include_tool_schemas: bool = False,
        include_verifier: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        tasks_by_scenario = self.tasks_by_scenario()
        scenarios = [scenario for scenario in sorted(tasks_by_scenario) if self.tools_for(scenario)]
        if not scenarios:
            raise ValueError("No scenarios with resolvable tool domains found; check gen_spec.jsonl")
        rng = random.Random(seed)
        rng.shuffle(scenarios)
        if limit_envs is not None:
            scenarios = scenarios[:limit_envs]
        val_count = max(1, int(round(len(scenarios) * val_frac))) if scenarios else 0
        val_envs = set(scenarios[:val_count])
        train: list[dict[str, Any]] = []
        val: list[dict[str, Any]] = []
        for scenario in scenarios:
            tasks = tasks_by_scenario[scenario]
            target = val if scenario in val_envs else train
            for item in tasks:
                target.append(
                    self.build_record(
                        item["scenario"],
                        item["task_id"],
                        item["task"],
                        include_tool_schemas=include_tool_schemas,
                        include_verifier=include_verifier,
                    )
                )
        return train, val


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
