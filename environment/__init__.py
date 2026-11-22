"""Isaac Lab spoon and powder physics package."""

from .action_protocol import ProbeAction, decode_probe_action, decode_powder_action

# Importing the physics class requires Isaac Lab and Torch.  Keep the small
# protocol helpers usable by data collectors and schema checks on machines
# that do not have the simulator installed.
try:  # pragma: no cover - depends on the Isaac runtime
    from .physics_env import (
        ParallelPowderWeighingDirectEnv,
        PowderCfg,
        PowderWeighingDirectEnv,
        PowderWeighingEnvCfg,
    )
except ModuleNotFoundError:  # pragma: no cover
    ParallelPowderWeighingDirectEnv = None  # type: ignore[assignment]
    PowderCfg = None  # type: ignore[assignment]
    PowderWeighingDirectEnv = None  # type: ignore[assignment]
    PowderWeighingEnvCfg = None  # type: ignore[assignment]

__all__ = [
    "ProbeAction",
    "decode_probe_action",
    "decode_powder_action",
    "ParallelPowderWeighingDirectEnv",
    "PowderCfg",
    "PowderWeighingDirectEnv",
    "PowderWeighingEnvCfg",
]
