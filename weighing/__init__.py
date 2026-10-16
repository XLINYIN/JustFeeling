"""Target-mass weighing components and perception adapter."""

# Keep importing this package light: task_environment imports Isaac Lab.
try:  # pragma: no cover - depends on the Isaac runtime
    from .task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
except ModuleNotFoundError:  # pragma: no cover
    PowderWeighingTaskEnv = None  # type: ignore[assignment,misc]
    PowderWeighingTaskEnvCfg = None  # type: ignore[assignment,misc]

__all__ = ["PowderWeighingTaskEnv", "PowderWeighingTaskEnvCfg"]
