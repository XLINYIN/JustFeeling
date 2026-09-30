# Perception agent

This package owns endpoint probing and the deterministic perception model that
will be frozen before weighing-agent training.

## Current model contract

`aor_latent.py` implements the current model. Each endpoint row contains five
values:

```text
[incline_one_hot, shake_one_hot, normalized_amplitude,
 normalized_speed, mass_after / mass_before]
```

The encoder is a masked DeepSets model and returns one deterministic
16-dimensional `latent_z`. It has no powder id, AoR input, absolute mass, pose,
probe index, or simulator parameter input. A continuous AoR regression head is
used only as training supervision; AoR is not supplied to the weighing agent.
The current catalog covers continuous AoR values from 15 degrees through 50
degrees.
The prepared deduplicated file contains 3,500 powder IDs, 500 powders in each
of the seven 5-degree bins, and 30 endpoint probes per powder.

Two encoder architectures are available. baseline uses a two-layer item
encoder and masked mean pooling. deep_set_attention_v2 uses residual item
blocks, masked mean pooling, masked max pooling, and learned attention pooling,
then a wider set encoder. Both architectures return the same 16-dimensional
latent interface and the same AoR head. V2 uses a hidden width of 256 and is
the current recommended architecture.

For every powder, training samples five independent unordered context subsets.
Each subset contains a uniformly sampled integer number of rows from 6 through
12, without replacement within that subset. Different subsets may overlap.
All five views use the same AoR label and all ten view pairs receive a latent
consistency loss. The split is 80% of complete powder IDs for training and
20% for testing; there is no validation split.

The training entry point is:

```bash
python perception/train_aor_latent.py \
  --input data/260010243/endpoint_probes_15_50_500x7_30_deduplicated/endpoint_probes_15_50_500x7_30_deduplicated.jsonl \
  --output-dir data/260010243/perception_aor_latent_15_50_5views \
  --architecture deep_set_attention_v2 --hidden-dim 256 \
  --latent-dim 16 --epochs 1000
```

On the four-GPU server, use `train_aor_latent_4gpu.sh`. The resulting
`aor_latent_latest.pt` is the only checkpoint intended for the new weighing
interface. The checkpoint records the AoR range, context range, number of
views, sampling policy, train/test powder IDs, and metrics. It must be frozen
before the weighing agent is trained.

## Endpoint collection

`run_endpoint_probes.py` imports `environment.PowderSpoonEnv`. Its default
protocol is `evaluate=False`, and each probe is independently refilled:

```text
reset/refill → measure m_before → Incline or Shake
→ measure m_after before reset → clear for the next probe
```

Incline uses 0–30 degrees at speed factor 0.15. Shake uses 2–15 mm and speed
factor 0.10–0.25. The collector keeps `probe_index` in JSON for traceability,
but it is never passed to the model.

## Training records

Raw endpoint JSONL files are kept as data. Old posterior checkpoints and
response-prediction results are not part of this model and have been removed.
The new trainer writes only deterministic-AoR checkpoints and `metrics.jsonl`.
