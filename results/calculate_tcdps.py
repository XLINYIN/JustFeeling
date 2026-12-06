"""Recompute TCDPS from published material-level summaries (Python standard library)."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def tcdps(mae_mg, capacity_mg, mean_actions, action_weight=1.0,
          absolute_reference_mg=1.0, capacity_reference_fraction=0.01):
    s_abs = 1.0 / (1.0 + mae_mg / absolute_reference_mg)
    s_cap = 1.0 / (1.0 + mae_mg / (capacity_reference_fraction * capacity_mg))
    return 100.0 * math.exp(
        (2 * math.log(s_abs) + 2 * math.log(s_cap)
         - action_weight * math.log(mean_actions)) / (4 + action_weight)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lambda', dest='action_weight', type=float, default=None,
                        help='Action weight; default is the published value (1).')
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name('summary.json').read_text(encoding='utf-8'))
    scales = data['reference_scales']
    weight = scales['lambda_action'] if args.action_weight is None else args.action_weight
    if not math.isfinite(weight) or weight < 0:
        parser.error('--lambda must be a finite nonnegative number')
    scores = {'JF-P': [], 'JF-E': []}
    print(f'TCDPS: lambda={weight:g}, absolute reference=1 mg, capacity reference=1%')
    print(f"{'Variant':<9} {'Material':<14} {'TCDPS':>8}")
    for row in data['rows']:
        score = tcdps(row['mae_mg'], row['capacity_mg'], row['mean_actions'], weight,
                      scales['absolute_error_mg'], scales['capacity_fraction'])
        if weight == scales['lambda_action']:
            assert math.isclose(score, row['tcdps'], abs_tol=1e-9), row
        scores[row['variant']].append(score)
        print(f"{row['variant']:<9} {row['material']:<14} {score:8.2f}")
    for variant, values in scores.items():
        if weight == scales['lambda_action']:
            assert math.isclose(mean(values), data['material_means'][variant]['tcdps'], abs_tol=1e-9)
        print(f'{variant:<9} {"Mean":<14} {mean(values):8.2f}')


if __name__ == '__main__':
    main()
