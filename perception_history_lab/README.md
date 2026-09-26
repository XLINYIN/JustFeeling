# Powder history learning lab

This directory is an isolated experiment for checking whether endpoint probe
history carries powder-specific information. It does not change the current
perception or weighing code.

## Data and split

`data/endpoint_probes.jsonl` is the 2,000-powder, 20,000-probe dataset copied
from the 10243 server. Each powder has ten independently refilled probes. The
features used here are only the protocol action and the endpoint retention
ratio; absolute mass, AoR, `powder_id`, and `probe_index` are excluded.

The split is performed twice by complete `powder_id` groups:

* 1,280 powders for training;
* 320 powders for model selection;
* 400 powders for the final test.

The original 400-powder test split uses seed `20260923`. The second split of
the original training portion uses seed `20260925`. No probes from one powder
cross a split boundary.

## Models

* `action_only`: response from the candidate action only. This is the proper
  baseline for measuring history gain.
* `deterministic_set`: DeepSets masked pooling directly predicts the response.
* `residual_set`: DeepSets encodes context and predicts a correction to the
  action-only response.
* `ridge_latent`: action-only response plus a learned eight-dimensional
  residual basis. The latent is estimated from a set of previous endpoint
  residuals by regularized least squares. This prevents the decoder from
  ignoring the latent and makes the history contribution explicit.

All set encoders are permutation invariant. Evaluation uses K = 0, 1, 3, 5,
and 9 context probes. A `foreign_k9` control replaces the context with probes
from another powder while keeping the target action unchanged.

## H100 run

The completed single-GPU run is in `h100_v1/` on the server. It used two
random seeds, 5,000 optimizer steps per model, batch size 512, and saved a
latest checkpoint and a best validation checkpoint for every model and seed.

Mean final test results over the two seeds:

| model | action-only / K0 ratio MAE | K=9 ratio MAE | K=9 mass MAE | foreign K=9 ratio MAE |
|---|---:|---:|---:|---:|
| action_only | 0.03601 | 0.03601 | 60.0 mg | 0.03601 |
| deterministic_set | — | 0.03612 | 60.1 mg | 0.04183 |
| residual_set | 0.03741 | 0.02799 | 46.8 mg | 0.04479 |
| **ridge_latent** | 0.03601 | **0.02451** | **41.2 mg** | 0.04738 |

For `ridge_latent`, increasing context from K=0 to K=9 reduces ratio MAE by
about 31.9% relative to the action-only baseline. Replacing the history with
foreign-powder probes increases the error to 0.04738. This matched-versus-
foreign gap is evidence that the latent is using powder-specific response
information rather than only learning the action response.

The improvement is strongest for Incline. On the final test, the ridge model
has about 0.038 ratio MAE and 64.3 mg mass MAE for Incline at K=9. Shake was
already easy for the action-only baseline, so its history gain is small.

## Reproduce

```bash
/opt/miniconda3/envs/isaaclab3/bin/python experiment.py \
  --input ../data/260010243/endpoint_probes.jsonl \
  --output h100_v1 \
  --steps 5000 --eval-every 500 --batch-size 512 \
  --models action_only deterministic_set residual_set ridge_latent \
  --seeds 41 43 --final-test
```

Add `--steps 10000` to continue each per-model checkpoint to 10,000 steps.
The resume signature prevents accidentally mixing data, split, or model
settings between runs.

## Cross-action control

The follow-up `h100_grouped/` run added `grouped_residual_set`, which pools
Incline and Shake context rows separately before forming one shared response
code. Its ordinary K=9 result was 0.02806 ratio MAE and 46.9 mg mass MAE,
similar to `residual_set`.

The controlled evaluation in `cross_action_results.json` used up to four
opposite-action context rows for every target. The grouped model reached
0.03652 ratio MAE, while the action-only baseline was 0.03602. The same
control using only low-amplitude context to predict high-amplitude targets
gave 0.07468 versus 0.07338 for action-only. Therefore the current data
supports a powder-specific response code mainly through same-action history,
especially Incline; it does not yet demonstrate a fully action-independent
flowability code. This is a data/response limitation, not a reason to claim
that the current latent is a physical AoR estimate.

## Longer training result

`h100_ridge_long/` is a fresh two-seed run with 20,000 steps per model. The
Ridge latent test ratio MAE decreased as the number of matched context probes
increased:

| context probes | ratio MAE |
|---:|---:|
| 0 | 0.03529 |
| 1 | 0.03242 |
| 3 | 0.02845 |
| 5 | 0.02488 |
| 9 | **0.02210** |

The corresponding K=9 mass MAE is **37.0 mg**, compared with 58.9 mg for the
action-only baseline. The matched-history gain is about 37.4% in ratio MAE.
Using foreign-powder histories gives 0.04656 ratio MAE, so the gain does not
come from the context count alone.
