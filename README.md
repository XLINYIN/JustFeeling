# Latent16 weighing agent (2-25 mm)

This branch contains the trained/tested 0.6 mm LatentTrueAction weighing agent with a 24-dimensional observation.

- Observation: seven task/action-history values, a 16-dimensional latent, and the history-count ratio.
- Action: shake 2-25 mm, speed 0.10-0.25 m/s, downward incline 0-30 degrees, roll 0-15 degrees.
- Training configuration: configs/latent_observation.json.
- Runtime code: environment/ and weighing/.

The branch includes every weighing policy checkpoint available for this run
under `checkpoints/`. The local AoR8TrueAction variant with shake 2-25 mm and
incline 0-45 degrees is excluded because it has no training or test run.
Perception implementations, endpoint records and collection code, perception
checkpoints, logs, and deployment code are external inputs. See
`PERFORMANCE.md` and `RELEASE_SCOPE.md`.
