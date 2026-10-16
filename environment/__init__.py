"""Isaac Lab spoon and powder physics package."""

from .action_protocol import ProbeAction, decode_probe_action

# Importing the physics class requires Isaac Lab and Torch.  Keep the small
# protocol helpers usable by data collectors and schema checks on machines
# that do not have the simulator installed.
try:  # pragma: no cover - depends on the Isaac runtime
    from .powder_env import PowderSpoonEnv, PowderSpoonEnvCfg
except ModuleNotFoundError:  # pragma: no cover
    PowderSpoonEnv = None  # type: ignore[assignment,misc]
    PowderSpoonEnvCfg = None  # type: ignore[assignment,misc]

__all__ = [
    "PowderSpoonEnv",
    "PowderSpoonEnvCfg",
    "ProbeAction",
    "decode_probe_action",
]
