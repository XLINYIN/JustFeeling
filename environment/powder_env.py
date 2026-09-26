"""Pure spoon and powder environment used by perception experiments.

The underlying Isaac Lab implementation is kept in :mod:`physics_env` so
that the numerically validated rigid-grain and Ruckig code remains in one
place.  This public class changes the task boundary: a probe advances the
physics and measures retained powder, but target-mass reward and weighing
episode termination are disabled.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .motion_controller import MotionKind
from .physics_env import ParallelPowderWeighingDirectEnv, PowderWeighingEnvCfg
from isaaclab.utils.configclass import configclass


@configclass
class PowderSpoonEnvCfg(PowderWeighingEnvCfg):
    """Configuration defaults for the perception-only environment."""

    observation_space = 6
    # Do not execute the weighing reset preparation automatically.  A probe
    # collector can explicitly settle/reload at its chosen boundary.
    auto_prepare_resets = False
    randomize_target_mass = False


class PowderSpoonEnv(ParallelPowderWeighingDirectEnv):
    """Parallel spoon/powder physics with no weighing task semantics.

    ``step_macro`` is the main public operation.  It accepts one primitive
    (``incline``, ``shake``, ``roll`` or ``settle``), runs it to completion,
    and returns the latest measurement.  The ``evaluate`` argument is kept in
    the signature for compatibility but defaults to ``False`` and only affects
    whether downstream callers request task metrics; this class always
    returns zero reward and never sets ``terminated``/``truncated`` from mass.
    """

    cfg: PowderSpoonEnvCfg

    def __init__(self, cfg: PowderSpoonEnvCfg, *args: Any, **kwargs: Any):
        self._perception_evaluate = False
        super().__init__(cfg, *args, **kwargs)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        """Return mass and action history without a target or AoR channel."""

        parent = super()._get_observations()["policy"]
        # Parent policy layout: current mass, target mass, mass change, AoR,
        # and four normalized action values.  None of target/AoR is part of a
        # powder-only observation.
        return {
            "policy": torch.cat((parent[:, 0:1], parent[:, 2:3], parent[:, -4:]), dim=-1)
        }

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return zeros, zeros.clone()

    def step_macro(
        self,
        kind: str | MotionKind | Sequence[str | MotionKind],
        amplitude: float | Sequence[float] = 0.0,
        speed_factor: float | Sequence[float] = 0.05,
        *,
        settle_time_s: float | None = None,
        max_env_steps: int | None = None,
        evaluate: bool = False,
    ):
        """Advance one primitive and return its post-action measurement."""

        return super().step_macro(
            kind,
            amplitude,
            speed_factor,
            settle_time_s=settle_time_s,
            max_env_steps=max_env_steps,
            evaluate=False,
        )

    def retained_mass_kg(self) -> np.ndarray:
        """Return current retained powder mass for every parallel environment."""

        metrics = self.get_powder_metrics(force_refresh=True)
        return metrics.mass_on_spoon_kg.detach().cpu().numpy().reshape(-1)


__all__ = ["PowderSpoonEnv", "PowderSpoonEnvCfg"]
