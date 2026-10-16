# JustFeeling weighing agents

This `main` branch is intentionally kept as a directory of pointers. The
three 0.6 mm powder weighing agents are organized by observation type and
action range:

| Branch | Observation | Action range |
| --- | --- | --- |
| `aor8-shake2-15mm-incline0-30` | AoR observation, 8D | Shake 2–15 mm, incline 0–30°, speed 0.10–0.25 m/s, roll 0–15° |
| `latent16-shake2-15mm-incline0-30` | Latent16 observation, 24D | Shake 2–15 mm, incline 0–30°, speed 0.10–0.25 m/s, roll 0–15° |
| `latent16-shake2-25mm-incline0-30` | Latent16 observation, 24D | Shake 2–25 mm, incline 0–30°, speed 0.10–0.25 m/s, roll 0–15° |

Each branch contains the weighing environment, policy/training code, the
matching experiment configuration, and the required USD scene assets.

Each branch also carries the policy checkpoints available for its selected
training run. See [the performance comparison](PERFORMANCE_COMPARISON.md) and
the branch-level performance files for checkpoint hashes and metrics:

- [AoR8 performance](https://github.com/XLINYIN/JustFeeling/blob/aor8-shake2-15mm-incline0-30/PERFORMANCE.md)
- [Latent16 narrow-action performance](https://github.com/XLINYIN/JustFeeling/blob/latent16-shake2-15mm-incline0-30/PERFORMANCE.md)
- [Latent16 wide-action performance](https://github.com/XLINYIN/JustFeeling/blob/latent16-shake2-25mm-incline0-30/PERFORMANCE.md)

Perception implementations, endpoint data collection code and records,
perception checkpoints, logs, deployment code, and the unfinished
`AoR8TrueAction` variant are intentionally outside this release. The selected
weighing policy checkpoints are included in the three version branches.

The branch-specific `RELEASE_SCOPE.md` files describe the external runtime
inputs that must be mounted before training or evaluation.
