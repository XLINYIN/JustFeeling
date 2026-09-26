# Weighing agent

This package contains the target-mass task boundary and the SAC learner. It
consumes the frozen perception latent through `perception_adapter.py`.

## Observation contract

The default perception-aware observation has 24 values:

```text
7 task values + 8 latent_mu + 8 latent_logvar + history_count / 9
```

The seven task values are current mass / initial mass, target mass / initial
mass, signed mass error / initial mass, and the four previous normalized action
values. AoR and simulator particle state are excluded. `--no-perception`
selects an explicit 7-value ablation; missing endpoint records never silently
turn into a zero latent.

`EpisodeLatentProvider` loads the endpoint JSONL, validates the requested number
of histories, and uses the committed frozen checkpoint. It returns one latent
per catalog powder and keeps it fixed across that weighing episode.

## Task environment

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

The task environment owns target mass, reward, success, overshoot and
termination. It does not import SAC. The SAC action remains four continuous
values, and the environment executes the fixed macro protocol:

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

## Learner checks and runs

A dependency-free learner smoke check uses the same 24-value schema:

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

A real Isaac run must provide the probe records and uses the committed
perception checkpoint by default:

```bash
$ISAACLAB_PYTHON weighing/run_isaac_ratio_sac.py \
  --probe-records data/260010243/endpoint_probes.jsonl \
  --history-count 5 --episodes 100
```

The four-GPU launcher is `multi_gpu_parallel_worker.py`; it synchronizes one
SAC network with distributed gradient averaging. It accepts the same
`--probe-records`, `--perception-checkpoint`, and `--history-count` arguments.
Checkpoints include the observation/action schema and reject old incompatible
observation dimensions during load.
