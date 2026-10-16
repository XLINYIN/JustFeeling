# Release scope: Latent16 / Shake 2–25 mm / Incline 0–30°

This branch is the 0.6 mm `LatentTrueAction` weighing agent with the same
24-dimensional observation as the narrow-action Latent16 branch.

The weighing action protocol is Shake 2–25 mm, speed 0.10–0.25 m/s, downward
incline 0–30°, and roll 0–15°. This is the wider-shake trained/tested variant;
the local AoR8TrueAction variant with a 0–45° incline is not included.

All available weighing policy checkpoints are included in `checkpoints/` and
described in `PERFORMANCE.md`. The JSON configuration uses `EXTERNAL_*`
placeholders. Mount the powder catalog, endpoint records, perception
checkpoint, and training output outside this branch before running. Perception
code and endpoint records are not part of this release; `weighing/perception_adapter.py`
remains only as the weighing-side interface to that external dependency.

The endpoint-only `environment/powder_env.py` collector is intentionally not
included.
