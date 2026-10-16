# Latent16 weighing agent (2-15 mm)

This branch contains the 0.6 mm powder weighing agent with a 24-dimensional observation.

- Observation: seven task/action-history values, a 16-dimensional latent, and the history-count ratio.
- Action: shake 2-15 mm, speed 0.10-0.25 m/s, downward incline 0-30 degrees, roll 0-15 degrees.
- Training configuration: configs/latent_observation.json.
- Runtime code: environment/ and weighing/.

The branch includes the available weighing policy checkpoint under
`checkpoints/`. Perception implementations, endpoint records and collection
code, perception checkpoints, logs, and deployment code are external inputs.
See `PERFORMANCE.md` and `RELEASE_SCOPE.md`.
