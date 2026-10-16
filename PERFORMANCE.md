# Performance and checkpoints

The figures below summarize the four rank logs from the selected 0.6 mm AoR8
training run. The raw episode and metric logs are not published with this
branch. `relative_error` is the absolute target-relative mass error at episode
termination; success means `relative_error <= 0.05` before overshoot or timeout.

## Training summary

| Measure | Value |
| --- | ---: |
| Recorded episodes | 6,768 |
| Gradient updates in episode logs | 0–14,717 |
| Overall mean relative error | 12.69% |
| Overall success rate | 45.36% |
| Overall overshoot rate | 54.00% |
| Overall timeout rate | 1.94% |
| Last 200 episode mean relative error | 5.31% |
| Last 200 success / overshoot / timeout | 64.5% / 35.5% / 0.0% |
| Final curriculum-window mean error | 5.38% |

The last-200 window is ordered by gradient update count and is the same
fine-grained unit used by the project plots. The final curriculum-window value
is the mean of the last `relative_error_window_mean` record from each rank.

## Published policy checkpoint

The checkpoint is the complete format-v2 SAC state, including actor, critics,
optimizers, replay state, and RNG state. The duplicate AoR deployment weight in
the local deployment tree has the same SHA256 and is represented by this one
canonical file.

| File | Training state | Size | SHA256 |
| --- | --- | ---: | --- |
| `checkpoints/sac_shared.pt` | 15,109 environment steps; 14,717 gradient updates | 5,552,315 B | `36B64936E31D2EA8BB65153721C22FA092BD494BBE16DE0F5127E05CF1E43629` |

The 200-episode window ending at this checkpoint is 5.31% mean relative
error, with 64.5% success, 35.5% overshoot, and 0.0% timeout.

Source run: `weighing_aor_observation_8d_1300`. The perception checkpoint and
endpoint catalog used by that run remain external to this branch.
