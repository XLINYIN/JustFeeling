# 2--25 mm deployment copy

This directory is a copy of the frozen endpoint perception network for the
merged catalog whose Shake amplitudes are normalized over 2--25 mm.

Files:

- `aor_latent_2_25_current.pt`: current default 10--15 history checkpoint.
- `aor_latent_context10_15_latest.pt`: same 10--15 history checkpoint under its training name.
- `aor_latent_v2_best.pt`: previous checkpoint kept for comparison.
- `predict_endpoint_2_25.py`: endpoint inference with Shake normalization `(mm-2)/23`.
- `predict_jsonl_2_25.py`: batch inference for JSONL powder records.

The batch script samples five unordered contexts per powder. Each context has
6--12 valid probes, matching the network training range, and reports mean/std
AoR plus the mean 16-D latent.


## Retrained checkpoint

`aor_latent_2_25_retrained_latest.pt` is the earlier 6--12 history model trained from scratch on
`endpoint_probes_2_25_with_incline_45.jsonl` with 3500 powder rows, a 80/20
powder-level split, 500 epochs, 16-D latent, and the 6--12 probe context range.
Use it for batch prediction with:

```bash
python predict_jsonl_2_25.py \
  --input endpoint_probes_2_25_with_incline_45.jsonl \
  --output predictions_retrained.jsonl \
  --checkpoint aor_latent_2_25_retrained_latest.pt \
  --device cuda:0
```

The fixed-seed evaluation produced 3500 predictions with mean AoR absolute error
4.02 degrees. The original checkpoint evaluated through this 2--25 mm adapter
was 8.24 degrees on the same protocol.


## Context 10--15 retraining

`aor_latent_2_25_current.pt` is the current model, trained with 10--15
endpoint records per context. It uses the same 3500-powder 80/20 split, network
architecture, latent size, and 500-epoch schedule as the 6--12 model.
The fixed-seed evaluation over 3500 powders gave 3.90 degrees mean AoR absolute
error, compared with 4.02 degrees for the 6--12 retrained model.

```bash
python predict_jsonl_2_25.py \
  --input endpoint_probes_2_25_with_incline_45.jsonl \
  --output predictions_context10_15.jsonl \
  --checkpoint aor_latent_context10_15_latest.pt \
  --device cuda:0 --min-context 10 --max-context 15
```
