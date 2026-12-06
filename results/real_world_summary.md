# Real-world weighing results

Final aggregate results for **JustFeeling-Precision (JF-P)** and **JustFeeling-Efficiency (JF-E)**, corresponding to Tables 7–9 of *JustFeeling: Precise Powder Weighing through Interactive Material Perception*.

Each method was evaluated on nine materials, with **10 trials per material**. JF-P uses a **20 mg** target; the JF-E evaluation covers larger targets in the **40–150 mg** range reported in the paper. The policies use deterministic action selection during deployment.

MAE is the mean absolute difference between dispensed and target mass. SD is the sample standard deviation of absolute error (denominator n − 1), not a confidence interval. Capacity is the material-specific full-spoon reference mass, not an individual trial's initial load. Capacity-normalized error is MAE / capacity, not error / target. Mean actions counts dispensing actions. All reported masses below are in mg.

Only material-level aggregates are provided; no individual trial readings are included.

## JF-P

| Material | n | MAE ± SD (mg) | Capacity (mg) | MAE / capacity | Mean actions | TCDPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NaCl | 10 | 1.23 ± 0.78 | 74 | 1.66% | 3.7 | 37.75 |
| NaHCO3 | 10 | 1.12 ± 0.90 | 102 | 1.10% | 5.2 | 39.59 |
| SiO2 | 10 | 1.04 ± 0.71 | 70 | 1.49% | 3.6 | 40.43 |
| Semolina | 10 | 1.45 ± 1.10 | 107 | 1.36% | 6.0 | 34.67 |
| Sugar | 10 | 1.18 ± 0.95 | 46 | 2.57% | 5.7 | 31.09 |
| SiC | 10 | 1.18 ± 0.63 | 85 | 1.39% | 3.3 | 40.71 |
| Calcite | 10 | 1.27 ± 0.89 | 97 | 1.31% | 4.2 | 38.69 |
| Graphite | 10 | 1.80 ± 1.49 | 54 | 3.33% | 5.8 | 25.93 |
| Iron powder | 10 | 0.91 ± 0.54 | 138 | 0.66% | 3.1 | 50.27 |
| **Nine-material mean** | — | **1.242** | **85.9** | **1.65%** | **4.51** | **37.68** |

For both variants, the metric definition, and aggregate data, see the [main results page](https://github.com/XLINYIN/JustFeeling/tree/main/results).

The overall row averages material-level statistics, including TCDPS. No pooled SD is reported. These final summaries supersede the earlier preliminary hardware measurements.
