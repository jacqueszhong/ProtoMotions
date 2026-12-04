# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure-prioritized reference-state initialization for mimic tasks.

MaskedManipulator (Tessler et al. 2025, Sec. 4.1.1, "Prioritized training")
over-samples the sequences where the tracker fails. With few (or one) clips the
useful granularity is *time within a clip*: this manager keeps a decayed
histogram of early-termination times per (motion, time-bin) and, with
probability ``prioritized_prob``, starts new episodes shortly before a
frequently-failed bin.

An episode that resets before the end of its clip is counted as a failure at
its last motion time (timeouts are only possible at ``max_episode_length``,
which mimic configs set far beyond the clip lengths).
"""
from dataclasses import dataclass, field
from typing import Optional

import torch

from protomotions.envs.motion_manager.config import MimicMotionManagerConfig
from protomotions.envs.motion_manager.mimic_motion_manager import MimicMotionManager


@dataclass
class PrioritizedMimicMotionManagerConfig(MimicMotionManagerConfig):
    _target_: str = (
        "protomotions.envs.motion_manager.prioritized_mimic_motion_manager."
        "PrioritizedMimicMotionManager"
    )
    prioritized_prob: float = field(default=0.5)
    bin_size: float = field(default=0.25)
    lookback: float = field(default=1.0)
    decay: float = field(default=0.999)
    max_bins: int = field(default=4096)


class PrioritizedMimicMotionManager(MimicMotionManager):
    config: PrioritizedMimicMotionManagerConfig

    def __init__(self, config, num_envs, env_dt, device, motion_lib, fixed_motion_ids_per_env=None):
        super().__init__(config, num_envs, env_dt, device, motion_lib, fixed_motion_ids_per_env)
        lengths = motion_lib.motion_lengths.to(device)
        self._num_bins_per_motion = torch.ceil(lengths / config.bin_size).long().clamp(min=1)
        self._bin_offsets = torch.cumsum(self._num_bins_per_motion, 0) - self._num_bins_per_motion
        total = int(self._num_bins_per_motion.sum().item())
        self.failure_counts = torch.zeros(total, device=device)
        self._bin_motion = torch.repeat_interleave(
            torch.arange(len(lengths), device=device), self._num_bins_per_motion
        )
        self._bin_start = (
            torch.arange(total, device=device) - self._bin_offsets[self._bin_motion]
        ).float() * config.bin_size

    def _record_failures(self, env_ids: torch.Tensor):
        mids = self.motion_ids[env_ids]
        times = self.motion_times[env_ids]
        lengths = self.motion_lib.motion_lengths[mids]
        failed = (times > 0) & (times + 2 * self.env_dt < lengths)
        if not failed.any():
            return
        bins = torch.clamp(
            (times[failed] / self.config.bin_size).long(),
            max=self._num_bins_per_motion[mids[failed]] - 1,
        )
        self.failure_counts.mul_(self.config.decay)
        self.failure_counts.index_add_(
            0, self._bin_offsets[mids[failed]] + bins,
            torch.ones(int(failed.sum()), device=self.failure_counts.device),
        )

    def sample_motions(self, env_ids: torch.Tensor, new_motion_ids: Optional[torch.Tensor] = None):
        if len(env_ids) > 0:
            self._record_failures(env_ids)
        super().sample_motions(env_ids, new_motion_ids)
        if len(env_ids) == 0 or self.failure_counts.sum() <= 0 or new_motion_ids is not None:
            return
        use = torch.rand(len(env_ids), device=self.device) < self.config.prioritized_prob
        # Keep explicit t=0 starts (init_start_prob) untouched.
        use &= self.motion_times[env_ids] > 0
        if not use.any():
            return
        ids = env_ids[use]
        bins = torch.multinomial(self.failure_counts, len(ids), replacement=True)
        start = self._bin_start[bins] - torch.rand(len(ids), device=self.device) * self.config.lookback
        mids = self._bin_motion[bins]
        lengths = self.motion_lib.motion_lengths[mids]
        self.motion_ids[ids] = mids
        self.motion_times[ids] = torch.minimum(start.clamp(min=0.0), lengths - 2 * self.env_dt)
