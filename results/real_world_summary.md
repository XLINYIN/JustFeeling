# Real-world weighing results

Final aggregate results for **JustFeeling-Precision (JF-P)** and **JustFeeling-Efficiency (JF-E)**, corresponding to Tables 7–9 of *JustFeeling: Precise Powder Weighing through Interactive Material Perception*.

Each method was evaluated on nine materials, with **10 trials per material**. JF-P uses a **20 mg** target; the JF-E evaluation covers larger targets in the **40–150 mg** range reported in the paper. The policies use deterministic action selection during deployment.

MAE is the mean absolute difference between dispensed and target mass. SD is the sample standard deviation of absolute error (denominator n − 1), not a confidence interval. Capacity is the material-specific full-spoon reference mass, not an individual trial's initial load. Capacity-normalized error is MAE / capacity, not error / target. Mean actions counts dispensing actions. All reported masses below are in mg.

Only material-level aggregates are provided; no individual trial readings are included.

## JF-E

| Material | n | MAE ± SD (mg) | Capacity (mg) | MAE / capacity | Mean actions | TCDPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NaCl | 10 | 2.53 ± 1.08 | 300 | 0.84% | 2.1 | 40.76 |
| NaHCO3 | 10 | 5.13 ± 3.11 | 396 | 1.30% | 3.5 | 27.03 |
| SiO2 | 10 | 2.63 ± 1.08 | 274 | 0.96% | 1.9 | 40.12 |
| Semolina | 10 | 6.09 ± 2.42 | 376 | 1.62% | 3.7 | 23.92 |
| Sugar | 10 | 2.01 ± 1.12 | 159 | 1.26% | 3.3 | 36.55 |
| SiC | 10 | 2.16 ± 0.85 | 344 | 0.63% | 2.4 | 43.59 |
| Calcite | 10 | 3.31 ± 2.22 | 332 | 1.00% | 2.9 | 34.16 |
| Graphite | 10 | 4.05 ± 1.56 | 197 | 2.06% | 4.3 | 25.00 |
| Iron powder | 10 | 2.20 ± 1.10 | 547 | 0.40% | 2.6 | 45.31 |
| **Nine-material mean** | — | **3.346** | **325.0** | **1.12%** | **2.97** | **35.16** |

For both variants, the metric definition, and aggregate data, see the [main results page](https://github.com/XLINYIN/JustFeeling/tree/main/results).

The overall row averages material-level statistics, including TCDPS. No pooled SD is reported. These final summaries supersede the earlier preliminary hardware measurements.
