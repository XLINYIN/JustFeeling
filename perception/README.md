# Perception agent

This package owns endpoint probing, unordered history encoding, the trained
behavioral latent, and the frozen inference interface used by the weighing
agent.

## Canonical model

`behavioral_latent.py` implements a masked DeepSets encoder. Each endpoint row
contains only:

```text
[incline_one_hot, shake_one_hot, amplitude, speed, retained_mass_ratio]
```

The encoder returns an 8-dimensional posterior (`mu`, `logvar`). A separate
decoder predicts the retained ratio for a candidate Incline or Shake action.
The model has no powder id, AoR, absolute mass, pose, probe index, or simulator
parameter input.

The completed H100 model is committed at
`checkpoints/behavioral_latent_seed41_best.pt`. `inference.py` provides the
single deployment interface:

```python
from perception.inference import FrozenPerceptionEncoder

encoder = FrozenPerceptionEncoder()
latent = encoder.encode(record["probes"][:5])
# latent.mu, latent.logvar, latent.history_count
```

The checkpoint is frozen before it is supplied to the weighing policy. A
weighing episode should use a fixed number of valid endpoint probes (currently
5 by default); the history is treated as an unordered set.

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

## Training and history experiments

The scripts in `history_lab/` reproduce the powder-group split, multi-target
response training and model-based action scoring. The committed summaries
record the H100 run on 20,000 endpoint probes. The action labels remain
experimental and are not required for the fixed random probe pipeline.
