# Powder and spoon environment

This package contains the Isaac Lab physics runtime for the spoon and rigid
powder only.  It has no SAC learner, replay buffer, target-mass reward, or
weighing termination policy.  The environment is intended to be used for
endpoint probes and for generating the fixed probe history that is later
encoded by the perception model.

## Public interface

```python
from environment.powder_env import PowderSpoonEnv, PowderSpoonEnvCfg

env = PowderSpoonEnv(PowderSpoonEnvCfg())
observation, info = env.reset()
observation, reward, terminated, truncated, info = env.step_macro(
    "incline", amplitude=20.0, speed_factor=0.15, evaluate=False
)
mass = env.get_powder_metrics().mass_on_spoon_kg
```

`step_macro` advances one Ruckig primitive (`incline`, `shake`, `roll`, or
`settle`) to completion.  `evaluate=False` is the default for this package:
the simulator advances and returns the measurement but never treats target
mass, overshoot, or task timeout as an episode termination.  A small internal
macro step limit still protects against a failed motion trajectory.

The physics implementation is copied from the validated parallel rigid-grain
runtime.  USD assets `727demo.usd` and `SimSpoon.usd` must remain together.
Isaac Lab's `SimulationApp` must be created before importing the physics
module.

The environment's public observation is deliberately minimal and contains
mass, previous mass, and the last primitive action.  Powder material
parameters and particle poses remain simulator-side and are available through
the measurement helpers only.

The target-mass task wrapper lives separately at
`weighing.task_environment.PowderWeighingTaskEnv`; it owns reward, success,
overshoot, and timeout semantics.  It is not imported by this package's probe
environment.
