#!/usr/bin/env python3
"""Complement-dataset sampler based on the previous AWM rollout loop.

This imports the existing sampler module and replaces its world-model
simulator with a complement-specific simulator that uses the compact
natural-language/tool-reference prompts in ``world_model_complement_prompt``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SIM_RL_ROOT = SCRIPT_DIR.parent / "sim_rl"
if str(SIM_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_RL_ROOT))

from awm_rl.agent import (  # noqa: E402
    _IM_END,
    _IM_END_TOKEN_ID,
    _as_text,
    AWMWorldModelSimulator,
)
from awm_rl.prompts import OBSERVATION_MARKER, strip_marker  # noqa: E402

from world_model_complement_prompt import (  # noqa: E402
    complement_action_block,
    complement_world_system_prompt,
    complement_world_user_prompt,
)


class ComplementWorldModelSimulator(AWMWorldModelSimulator):
    """World-model simulator with complement-specific NL/tool-reference prompts."""

    async def simulate_tool_calls(
        self,
        messages: list[dict[str, Any]],
        tool_calls: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        prefix, completed, _ = self._messages_to_turns(messages, tool_schemas)
        current = complement_action_block(tool_calls, tool_schemas)
        system = complement_world_system_prompt(tool_schemas, stable_key=str(len(completed)))
        prompt = complement_world_user_prompt(prefix, completed, current)
        client = self._clients[int(__import__("time").time()) % len(self._clients)]
        response = await client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=[_IM_END],
            extra_body={"stop_token_ids": [_IM_END_TOKEN_ID]},
        )
        if response.choices:
            message = response.choices[0].message
            content = _as_text(message.content)
            reasoning = _as_text(getattr(message, "reasoning_content", None))
            if OBSERVATION_MARKER in content:
                raw = content
            elif OBSERVATION_MARKER in reasoning:
                raw = reasoning
            else:
                raw = content or reasoning
        else:
            raw = ""
        observation = strip_marker(raw or "", OBSERVATION_MARKER)
        record = {"message": observation, "base_url": str(client.base_url)}
        return observation, record


def _load_base_module():
    base_path = SCRIPT_DIR / "sample_trajectories.py"
    spec = importlib.util.spec_from_file_location("sample_trajectories", base_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {base_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BASE = _load_base_module()
_BASE.AWMWorldModelSimulator = ComplementWorldModelSimulator


if __name__ == "__main__":
    raise SystemExit(_BASE.main())
