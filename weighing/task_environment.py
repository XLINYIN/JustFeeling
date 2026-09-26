"""Task-facing wrapper around the spoon/powder physics runtime.

This module contains only the target-mass task boundary.  SAC networks and
replay are intentionally kept in sibling modules.  Keeping this adapter
separate lets endpoint collection import ``environment.PowderSpoonEnv``
without importing any weighing reward or termination logic.
"""

from __future__ import annotations

from collections.abc import Sequence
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


class PowderWeighingTaskEnv(ParallelPowderWeighingDirectEnv):
    """Parallel weighing environment with no dependency on a SAC learner.

    The inherited action protocol is the fixed Roll → Incline → Shake →
    restore macro.  ``step`` returns the task observation, reward, terminal
    flags, and task outcome metadata.  A frozen perception model can be
    attached by the trainer through :meth:`set_episode_latent`; the latent is
    not used by the simulator and therefore does not leak simulator-side
    powder parameters into the policy observation.
    """

    cfg: PowderWeighingTaskEnvCfg

    def __init__(self, cfg: PowderWeighingTaskEnvCfg, *args: Any, **kwargs: Any):
        self._episode_latent_mu: torch.Tensor | None = None
        self._episode_latent_logvar: torch.Tensor | None = None
        super().__init__(cfg, *args, **kwargs)

    def set_episode_latent(
        self,
        latent_mu: torch.Tensor | Sequence[float],
        latent_logvar: torch.Tensor | Sequence[float] | None = None,
    ) -> None:
        """Store an episode-fixed perception posterior for trainer use.

        The environment deliberately does not concatenate this tensor into
        its raw observation.  ``weighing.perception_adapter`` performs that
        composition, making the latent interface explicit and testable.
        """

        mu = torch.as_tensor(latent_mu, dtype=torch.float32, device=self.device).reshape(-1)
        if not torch.isfinite(mu).all():
            raise ValueError("latent_mu must contain finite values")
        if latent_logvar is None:
            logvar = None
        else:
            logvar = torch.as_tensor(
                latent_logvar, dtype=torch.float32, device=self.device
            ).reshape(-1)
            if logvar.shape != mu.shape or not torch.isfinite(logvar).all():
                raise ValueError("latent_logvar must match finite latent_mu")
        self._episode_latent_mu = mu.detach().clone()
        self._episode_latent_logvar = None if logvar is None else logvar.detach().clone()

    def clear_episode_latent(self) -> None:
        self._episode_latent_mu = None
        self._episode_latent_logvar = None

    @property
    def episode_latent(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return the frozen posterior set for the current episode."""

        return self._episode_latent_mu, self._episode_latent_logvar

    def get_task_observation(self) -> torch.Tensor:
        """Return target/mass/action channels without legacy AoR.

        The raw inherited policy observation remains eight dimensional for
        compatibility with old checkpoint runners.  New perception-aware
        trainers should use this seven dimensional task view and append the
        latent with ``weighing.perception_adapter``.
        """

        raw = self._get_observations()["policy"]
        if raw.shape[-1] != 8:
            raise RuntimeError(f"unexpected raw task observation: {raw.shape}")
        return torch.cat((raw[:, 0:3], raw[:, 4:8]), dim=-1)


__all__ = ["PowderWeighingTaskEnv", "PowderWeighingTaskEnvCfg"]
