"""Miles-compatible data source for prepared AWM JSONL."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any

from miles.rollout.data_source import DataSource
from miles.utils.types import Sample

from awm_rl.dataloader import AWMRLRecord, parse_awm_record, read_jsonl


class AWMRLJsonlDataSource(DataSource):
    """Read prepared AWM JSONL and preserve task-local metadata.

    Each record already contains only the task's scenario and tool domain.
    The agent resolves full OpenAI tool schemas on demand from
    ``gen_spec.jsonl`` via ``awm_rl.tool_catalog``.
    """

    def __init__(self, args):
        self.args = args
        self.epoch_id = 0
        self.sample_group_index = 0
        self.sample_index = 0
        self.sample_offset = 0
        self.metadata = {}
        self.sample_buffer = []

        input_path = Path(args.prompt_data)
        raw_limit = os.environ.get("MILES_PROMPT_DATA_LIMIT", "").strip()
        limit = int(raw_limit) if raw_limit else None

        self.input_path = input_path
        self.dataset: list[AWMRLRecord] = []
        for record in read_jsonl(input_path, limit):
            parsed = parse_awm_record(record)
            if parsed is not None:
                self.dataset.append(parsed)

        if getattr(self.args, "rollout_shuffle", False):
            self._shuffle_dataset()

        if not self.dataset:
            raise ValueError(f"No usable AWM RL samples loaded from {input_path}")

    def _shuffle_dataset(self):
        seed = int(getattr(self.args, "rollout_seed", 0) or 0) + self.epoch_id
        random.Random(seed).shuffle(self.dataset)

    def _make_sample(self, item: AWMRLRecord) -> Sample:
        return Sample(prompt=item.prompt, label=item.label, metadata=dict(item.metadata))

    def _make_samples(self, items: list[AWMRLRecord]) -> list[Sample]:
        return [self._make_sample(item) for item in items]

    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        if not self.dataset:
            return []
        samples = self.sample_buffer[:num_samples]
        del self.sample_buffer[: len(samples)]
        num_samples -= len(samples)
        if num_samples == 0:
            return samples

        if self.sample_offset + num_samples <= len(self.dataset):
            prompt_samples = self._make_samples(self.dataset[self.sample_offset : self.sample_offset + num_samples])
            self.sample_offset += num_samples
        else:
            prompt_samples = self._make_samples(self.dataset[self.sample_offset :])
            num_samples -= len(prompt_samples)
            self.epoch_id += 1
            if getattr(self.args, "rollout_shuffle", False):
                self._shuffle_dataset()
            prompt_samples += self._make_samples(self.dataset[:num_samples])
            self.sample_offset = num_samples

        for prompt_sample in prompt_samples:
            group = []
            for _ in range(self.args.n_samples_per_prompt):
                sample = copy.deepcopy(prompt_sample)
                sample.group_index = self.sample_group_index
                sample.index = self.sample_index
                self.sample_index += 1
                group.append(sample)
            self.sample_group_index += 1
            samples.append(group)
        return samples

    def add_samples(self, samples: list[list[Sample]]):
        self.sample_buffer.extend(samples)

    def save(self, rollout_id):
        if not getattr(self.args, "rollout_global_dataset", False):
            return
        path = Path(self.args.save) / f"rollout/global_dataset_state_dict_{rollout_id}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "sample_offset": self.sample_offset,
            "epoch_id": self.epoch_id,
            "sample_group_index": self.sample_group_index,
            "sample_index": self.sample_index,
            "metadata": self.metadata,
        }
        import torch

        torch.save(state, path)

    def load(self, rollout_id=None):
        if not getattr(self.args, "rollout_global_dataset", False) or getattr(self.args, "load", None) is None:
            return
        path = Path(self.args.load) / f"rollout/global_dataset_state_dict_{rollout_id}.pt"
        if not path.exists():
            return
        import torch

        state_dict = torch.load(path)
        self.sample_offset = state_dict.get("sample_offset", 0)
        self.epoch_id = state_dict.get("epoch_id", 0)
        self.sample_group_index = state_dict.get("sample_group_index", 0)
        self.sample_index = state_dict.get("sample_index", 0)
        self.metadata = state_dict.get("metadata", {})
        if getattr(self.args, "rollout_shuffle", False):
            self._shuffle_dataset()

    def __len__(self) -> int:
        return len(self.dataset)
