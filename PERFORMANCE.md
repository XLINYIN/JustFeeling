# Performance and checkpoints

The figures below summarize the four rank logs from the selected 0.6 mm
LatentTrueAction wide-shake training run. Raw episode and metric logs are not
published with this branch. `relative_error` is the absolute target-relative
mass error at episode termination; success means `relative_error <= 0.05`
before overshoot or timeout.

## Training summary

| Measure | Value |
| --- | ---: |
| Recorded episodes | 10,932 |
| Gradient updates in episode logs | 0–14,695 |
| Overall mean relative error | 22.94% |
| Overall success rate | 39.75% |
| Overall overshoot rate | 60.23% |
| Overall timeout rate | 0.055% |
| Last 200 episode mean relative error | 4.47% |
| Last 200 success / overshoot / timeout | 73.5% / 26.5% / 0.0% |
| Final curriculum-window mean error | 4.45% |

The last-200 window is ordered by gradient update count and is the same
fine-grained unit used by the project plots. The final curriculum-window value
is the mean of the last `relative_error_window_mean` record from each rank.

## Published policy checkpoints

Every checkpoint present in the selected run is included. Each is the complete
format-v2 SAC state, including actor, critics, optimizers, replay state, and RNG
state. The stage files are snapshots taken immediately before the named
curriculum transition.

| File | Training state | 200-episode window at checkpoint | Size | SHA256 |
| --- | --- | --- | ---: | --- |
| `checkpoints/curriculum_stage_01_before_stage_02.pt` | 9,892 environment steps; 9,497 gradient updates | 5.70% error; 67.0% success; 33.0% overshoot; 0.0% timeout | 7,071,339 B | `453478B53ABB1203DD8E2A96F573932C4E23A84D0F211CDB78EAFB16412C18E1` |
| `checkpoints/curriculum_stage_02_before_stage_03.pt` | 10,486 environment steps; 10,091 gradient updates | 4.59% error; 71.5% success; 28.5% overshoot; 1.0% timeout | 7,252,651 B | `EE2ADF7C917C6ABB7F58C020A888DE61BF30DD6A9B0DDE8AD3961BEF9B8E9301` |
| `checkpoints/curriculum_stage_03_before_stage_04.pt` | 10,876 environment steps; 10,481 gradient updates | 4.48% error; 73.0% success; 27.0% overshoot; 0.0% timeout | 7,371,499 B | `841E4F7808AFBA8D8CF6BE98A9B3959921BE81FD0FDB10F003896A5820DE0BF8` |
| `checkpoints/sac_shared_snapshot_20261007_220123.pt` | 14,111 environment steps; 13,716 gradient updates | 4.20% error; 75.0% success; 25.0% overshoot; 0.0% timeout | 8,354,427 B | `F5C459C36A3398FFE47E479EE565FB384662F411C5CE47E2123367DBC3206C89` |
| `checkpoints/sac_shared.pt` | 15,090 environment steps; 14,695 gradient updates | 4.47% error; 73.5% success; 26.5% overshoot; 0.0% timeout | 8,651,515 B | `AADD6F34FDAFC9263B7872A82101C9020E804ABFB99F0CD3474BDE4D137C244F` |

Source run: `weighing_latent_true_action_24d_1300_incline30_aor2_25`. The
perception checkpoint and endpoint catalog used to construct the latent remain
external to this branch.
