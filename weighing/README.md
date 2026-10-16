# Weighing agent

This package contains the target-mass task boundary and the SAC learner. It
consumes the frozen perception latent through `perception_adapter.py`.

The canonical trial configuration is `../configs/latent_observation.json`.
The runner and distributed worker require this file; catalog, perception
checkpoint, particle count, target distribution, reward, curriculum, and
checkpoint paths are not duplicated in shell arguments.

## Observation contract

The current perception-aware observation has 24 values:

```text
7 task values + 16 deterministic latent_z + history_count / 15
```

The seven task values are current mass / initial mass, target mass / initial
mass, mass removed by the previous action / initial mass, and the four previous
normalized action values. AoR and simulator particle state are excluded. The
latent is computed once from 15 endpoint records before weighing and is fixed
for the episode; missing endpoint records never silently turn into a zero latent.

`EpisodeLatentProvider` loads the endpoint JSONL, validates the requested number
of histories (10--15), and loads the frozen 16-D deployment checkpoint. It
returns one deterministic latent per catalog powder and keeps it fixed across
that weighing episode. The old posterior `mu/logvar` interface is no longer
used by the current trainer.

## Task environment

Each reset samples a target uniformly from **30%–70% of the measured initial
mass**. Success requires `abs(final-target)/target <= 0.05`; overshoot is a
terminal failure.

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

The task environment owns target mass, reward, success, overshoot and
termination. It does not import SAC. The weighing action maps to Shake 2--25
mm, speed factor 0.10--0.25, downward Incline 0--30 degrees at fixed speed
factor 0.15, and Roll 0--15 degrees. The SAC action remains four continuous
values, and the environment executes the fixed macro protocol:

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

The endpoint catalog supplies powder geometry and AoR; the simulator uses 1,300
particles for every powder. Density and numerical mass scale remain physics
parameters, while absolute mass is not a policy/reward feature.

## Learner checks and runs

A dependency-free learner smoke check uses the same 24-value schema:

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

A real Isaac run reads the complete trial from one JSON file:

```bash
bash run_visual_headful.sh
```

The launcher is `multi_gpu_parallel_worker.py`; one rank per visible GPU collects
transitions while rank 0 is the central learner. Rank 0 owns the only replay
buffer, appends transitions gathered from all ranks, performs SAC updates, and
broadcasts the updated actor, critics, entropy parameter, and gradient counter
back to the samplers.
The checkpoint includes the global replay buffer and optimizer state, so a
restart resumes the central learner rather than creating four independent
learning histories. Checkpoints include the observation/action schema and
reject old incompatible observation dimensions during load.

## Full latent training and recovery

`train_max_gpu.sh` runs the perception-aware experiment only. Its defaults
cover the endpoint-backed catalog in the 15--50 degree range, eight
environments per GPU, a 50-second weighing episode, and `learning_starts=400`.
Each rank loads eight powder rows at a time and rebuilds its Isaac environment
after every local batch, so geometry parameters such as trimer fraction remain
matched to the latent history.

The shared checkpoint is `sac_shared.pt`; it is written by rank 0 and contains
the global replay buffer, optimizer state, environment and gradient counters,
and PyTorch RNG state. The workers synchronize before loading each new powder batch, so the
AoR slots remain balanced across all ranks. `metrics_rankN.jsonl` records losses, replay size, rewards, and global
steps; `episodes_rankN.jsonl` records success, overshoot, timeout, target mass,
and retained mass.

## AoR curriculum

The default launcher uses a four-stage curriculum over the endpoint JSONL
catalog. Stage 0 samples only 30--35 degrees. At each synchronized powder
batch boundary, when the synchronized mean
relative mass error over the latest 200 completed episodes is at most 5% (and
at least 200 episodes have been observed), the next stage adds one adjacent
5-degree bin on each side. Stage 1 covers 25--40, stage 2 covers 20--45, and
stage 3 covers the full 15--50 degree range. Every
environment batch is globally balanced across the currently unlocked bins. If
the 16 global environment slots cannot be divided exactly (the three-bin
stage gives 6/5/5), the extra slot rotates between bins and the counts are
equal over the three-batch cycle. Within each bin, rows are drawn from a
deterministic shuffled permutation without replacement; once a permutation is
exhausted, a new seeded permutation is generated. This avoids catalog-order
bias while keeping restart behavior reproducible. The stage and batch cursor are written to each rank's
`progress_rankN.json` and restored on restart. Per episode,
`relative_error = abs(retained_mass - target_mass) / target_mass` is recorded
in `episodes_rankN.jsonl`; stage changes are recorded in
`metrics_rankN.jsonl` as `curriculum_update` events.

The launcher writes to the separate default run directory
`data/260010243/weighing_latent_true_action_24d_1300_incline30_aor2_25`, so it does not mix
central-learner metrics or replay with older runs. Override the JSON checkpoint
and log paths when resuming a specific central run.
