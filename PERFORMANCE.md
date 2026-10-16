# Performance and checkpoints

The figures below summarize the four rank logs from the selected 0.6 mm
Latent16 narrow-action training run. Raw episode and metric logs are not
published with this branch. `relative_error` is the absolute target-relative
mass error at episode termination; success means `relative_error <= 0.05`
before overshoot or timeout.

## Training summary

| Measure | Value |
| --- | ---: |
| Recorded episodes | 6,517 |
| Gradient updates in episode logs | 0–14,203 |
| Overall mean relative error | 13.29% |
| Overall success rate | 44.15% |
| Overall overshoot rate | 54.92% |
| Overall timeout rate | 2.84% |
| Last 200 episode mean relative error | 4.12% |
| Last 200 success / overshoot / timeout | 69.5% / 28.0% / 3.5% |
| Final curriculum-window mean error | 4.18% |

The last-200 window is ordered by gradient update count and is the same
fine-grained unit used by the project plots. The final curriculum-window value
is the mean of the last `relative_error_window_mean` record from each rank.

## Published policy checkpoint

The checkpoint is the complete format-v2 SAC state, including actor, critics,
optimizers, replay state, and RNG state.

| File | Training state | Size | SHA256 |
| --- | --- | ---: | --- |
| `checkpoints/sac_shared.pt` | 14,537 environment steps; 14,149 gradient updates | 8,540,987 B | `5ACA2CDEEA1A3072DA52489F3FED374559C341DF4AA43B7D621B8F4802FFBD69` |

The 200-episode window ending at this checkpoint is 4.21% mean relative
error, with 68.5% success, 29.0% overshoot, and 3.5% timeout.

Source run: `weighing_latent_observation_24d_1300`. The 16-D perception
checkpoint and endpoint catalog used to construct the latent remain external
to this branch.
