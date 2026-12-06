# Real-world weighing results

Final aggregate results for **JustFeeling-Precision (JF-P)** and **JustFeeling-Efficiency (JF-E)**, corresponding to Tables 7–9 of *JustFeeling: Precise Powder Weighing through Interactive Material Perception*.

Each method was evaluated on nine materials, with **10 trials per material**. JF-P uses a **20 mg** target; the JF-E evaluation covers larger targets in the **40–150 mg** range reported in the paper. The policies use deterministic action selection during deployment.

MAE is the mean absolute difference between dispensed and target mass. SD is the sample standard deviation of absolute error (denominator n − 1), not a confidence interval. Capacity is the material-specific full-spoon reference mass, not an individual trial's initial load. Capacity-normalized error is MAE / capacity, not error / target. Mean action counts refer to dispensing actions. All reported masses below are in mg.

Only material-level aggregates are provided; no individual trial readings are included.

## JustFeeling-Precision (JF-P)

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

## JustFeeling-Efficiency (JF-E)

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

## Triple-Criteria Dispensing Performance Score

For a method–material pair, let $E$ be MAE, $C$ full-spoon capacity, and $\bar N$ mean dispensing actions. Define

$$
S_{\mathrm{abs}}=\left(1+\frac{E}{e_0}\right)^{-1},\qquad
S_{\mathrm{cap}}=\left(1+\frac{E}{r_0C}\right)^{-1},
$$

$$
\mathrm{TCDPS}_{\lambda}=100\left(S_{\mathrm{abs}}^2 S_{\mathrm{cap}}^2\bar N^{-\lambda}\right)^{1/(4+\lambda)}.
$$

Here $e_0=1$ mg, $r_0=0.01$, and the reported scores use $\lambda=1$, giving weights **2:2:1** to absolute precision, capacity-normalized precision, and action efficiency. Higher scores are better. The score is computed from each method–material pair's aggregate MAE, capacity, and mean actions; it is not an average of trial-level scores. Once MAE is known, target mass is not a separate input to TCDPS.

For equal capacity, an application-specific indifference between configuration A and a more accurate but slower configuration B can be expressed as

$$
\lambda=
\frac{2\ln(S_{\mathrm{abs},B}/S_{\mathrm{abs},A})+2\ln(S_{\mathrm{cap},B}/S_{\mathrm{cap},A})}
{\ln(\bar N_B/\bar N_A)}.
$$

This calibration assumes $E_B<E_A$ and $\bar N_B>\bar N_A\ge1$ at the same capacity. A common chosen $\lambda$ must be used when comparing methods.

The nine-material mean is the unweighted arithmetic mean of the nine material-level values in each column. In particular, mean TCDPS is **not** obtained by inserting the overall mean MAE, capacity, and actions into the nonlinear score formula. No pooled SD is implied by the overall row. JF-P and JF-E have different target settings and capacities.

## Data and reproduction

[Aggregate JSON](summary.json) contains all 18 method–material summaries. Recalculate the scores with Python (standard library only):

```bash
python results/calculate_tcdps.py
# Optional alternative action weight:
python results/calculate_tcdps.py --lambda 0.5
```

Values were checked against the final experiment workbook; the calculation uses unrounded aggregate values and rounds only for display. This update supersedes earlier preliminary hardware result tables.
