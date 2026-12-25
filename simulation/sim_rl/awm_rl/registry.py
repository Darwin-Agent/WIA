"""Explicit component registry for the self-contained AWM RL package."""
from __future__ import annotations

import importlib
from typing import Any, Dict


COMPONENTS: Dict[str, str] = {
    "tools": "awm_rl.tool_catalog.resolve_tool_schemas",
    "system_prompt": "awm_rl.prompts.agent_system_prompt",
    "world_system_prompt": "awm_rl.prompts.world_system_prompt",
    "parse_tool_calls": "awm_rl.agent.parse_tool_calls",
    "data_loader": "awm_rl.dataloader.AWMRLDataLoader",
    "data_source": "awm_rl.data_source.AWMRLJsonlDataSource",
    "reward": "awm_rl.reward.custom_rm",
    "agent": "awm_rl.agent.run_agent",
    "train_rollout": "awm_rl.fully_async_rollout.JsonlFullyAsyncRolloutFn",
    "eval_rollout": "awm_rl.fully_async_rollout.JsonlFullyAsyncRolloutFn",
    "real_environment": "awm_rl.real_environment.AWMRealEnvironmentClient",
}


def get_component(name: str) -> Any:
    path = COMPONENTS.get(name)
    if path is None:
        raise KeyError(f"Unknown AWM RL component: {name}")
    module_path, separator, attr = path.rpartition(".")
    if not separator:
        raise ValueError(f"Invalid component path: {path}")
    module = importlib.import_module(module_path)
    return getattr(module, attr)


def component_path(name: str) -> str:
    return COMPONENTS[name]


__all__ = ["COMPONENTS", "component_path", "get_component"]
