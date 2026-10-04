# Latent observation weighing training result

This record is the completed four-GPU training run copied from the training host on 2026-10-04. The source files in this branch were synchronized from the exact server directory used for the run.

- Run directory: `data/260010243/weighing_latent_observation_24d_1300`
- Parallel environments: 8 per GPU (32 total)
- Final curriculum stage: stage 3 (`15--50` degrees)
- Recorded episodes: 6,517
- Latest replay size: 14,569 transitions
- Latest gradient steps: 14,181
- Last 200 episodes: 69.5% success, mean absolute error 4.12%, median absolute error 3.41%
- Final checkpoint: `checkpoints/sac_shared.pt` (8,540,987 bytes)
- Final checkpoint SHA-256: `5aca2cdeea1a3072da52489f3fed374559c341df4aa43b7d621b8f4802ffbd69`

The raw episode logs, metrics, progress files, and the final checkpoint are preserved under the run directory.
