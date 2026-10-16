# Performance comparison

This comparison uses the four-rank episode and metric logs for the selected
0.6 mm training runs. The raw logs are not included in the repository. Each
`last 200` value is calculated after ordering episodes by gradient update count;
it matches the project's 200-episode fine-grained metric. Overall values cover
all recorded episodes, including early curriculum stages, so they should not be
read as final-policy performance.

| Branch | Observation / action | Episodes | Max gradient updates | Overall mean error | Last 200 mean error | Last 200 success | Last 200 overshoot | Last 200 timeout | Checkpoints |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aor8-shake2-15mm-incline0-30` | AoR8; shake 2–15 mm; incline 0–30° | 6,768 | 14,717 | 12.69% | 5.31% | 64.5% | 35.5% | 0.0% | 1 |
| `latent16-shake2-15mm-incline0-30` | Latent16; shake 2–15 mm; incline 0–30° | 6,517 | 14,203 | 13.29% | 4.12% | 69.5% | 28.0% | 3.5% | 1 |
| `latent16-shake2-25mm-incline0-30` | Latent16; shake 2–25 mm; incline 0–30° | 10,932 | 14,695 | 22.94% | 4.47% | 73.5% | 26.5% | 0.0% | 5 |

The narrow Latent16 run has the lowest last-200 mean error. The wide-shake
Latent16 run has the highest last-200 success rate and the lowest last-200
overshoot rate, while its all-episode mean is pulled upward by early training.
The AoR8 run is the only 8-dimensional observation policy. These are run-level
summaries, not a matched-seed benchmark; the action ranges and training
histories differ.

For checkpoint details, see each branch's `PERFORMANCE.md`.
