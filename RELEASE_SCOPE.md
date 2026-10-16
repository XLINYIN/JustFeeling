# Release scope: AoR8 / Shake 2–15 mm / Incline 0–30°

This branch is the 0.6 mm powder weighing agent with an 8-dimensional AoR
observation. It contains the simulator environment, SAC weighing code,
launcher scripts, the catalog loader, and the two USD scene assets.

The observation fields are the mass and target ratios, previous mass change,
normalized predicted AoR, and the previous shake/roll action values. The
action protocol is Shake 2–15 mm, speed 0.10–0.25 m/s, downward incline 0–30°,
and roll 0–15°.

The available weighing policy checkpoint is included in `checkpoints/` and is
described in `PERFORMANCE.md`. The JSON configuration uses `EXTERNAL_*`
placeholders. Mount the powder catalog, endpoint records, perception
checkpoint, and training output outside this branch before running. Perception
code and endpoint records are not part of this release; `weighing/perception_adapter.py`
remains only as the weighing-side interface to that external dependency.

The endpoint-only `environment/powder_env.py` collector is intentionally not
included.

The local `AoR8TrueAction` variant with the wider action range is excluded
because it has no training or test run yet.
