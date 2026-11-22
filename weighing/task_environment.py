"""Task-facing wrapper around the spoon/powder physics runtime.

This module contains only the target-mass task boundary.  SAC networks and
replay are intentionally kept in sibling modules.  Keeping this adapter
separate lets endpoint collection import ``environment.PowderSpoonEnv``
without importing any weighing reward or termination logic.
"""

from __future__ import annotations

from typing import Any

import torch

from environment.physics_env import (
    ParallelPowderWeighingDirectEnv,
    PowderWeighingEnvCfg,
)
from isaaclab.utils.configclass import configclass


@configclass
class PowderWeighingTaskEnvCfg(PowderWeighingEnvCfg):
    """Configuration for target-mass weighing episodes."""

    # The task boundary owns target/reward/termination.  Reset preparation is
    # enabled here because weighing starts from the same settled initial pose
    # used by the historical SAC experiments.
    auto_prepare_resets = True
    use_target_ratio = True
    target_ratio_range = (0.10, 0.60)


class PowderWeighingTaskEnv(ParallelPowderWeighingDirectEnv):
    """Parallel weighing environment with no dependency on a SAC learner.

    The inherited action protocol is the fixed Incline → Shake →
    restore → fixed 5-degree Roll macro.  ``step`` returns the fixed eight-dimensional normalized
    observation, reward, terminal flags, and task outcome metadata.  The
    trainer assigns one frozen AoR degree value per powder before reset.
    """

    cfg: PowderWeighingTaskEnvCfg

    def get_task_observation(self) -> torch.Tensor:
        """Return the complete normalized eight-dimensional observation."""

        return self._get_observations()["policy"]


__all__ = ["PowderWeighingTaskEnv", "PowderWeighingTaskEnvCfg"]

