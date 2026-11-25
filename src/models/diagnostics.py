"""Summarize development calibration and contact-capacity gains without exporting scores."""
import json

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src.models.compare import OUTPUT


def capture_at_capacity(y, scores, capacity):
    """Use the random tie-breaking expectation at the capacity boundary."""
    k = int(len(y) * capacity)
    if k < 1 or k > len(y) or y.sum() == 0:
        raise ValueError("Capacity and positive support must permit comparison")
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    above, tied = scores > cutoff, scores == cutoff
    fraction = (k - above.sum()) / tied.sum()
    return float((y[above].sum() + fraction * y[tied].sum()) / y.sum())


def main():
    baseline = pd.read_csv(OUTPUT / "metrics/baseline_oof.csv")
    advanced = pd.read_csv(OUTPUT / "metrics/advanced_oof.csv")
    if not np.array_equal(baseline.target, advanced.target):
        raise ValueError("Inconsistent development alignment")
    y = baseline.pop("target").to_numpy()
    all_scores = pd.concat([baseline, advanced.drop(columns="target")], axis=1)
    results = {}
    for label, scores in all_scores.items():
        fraction, predicted = calibration_curve(y, scores, n_bins=10, strategy="quantile")
        results[label] = {
            "mean_score": float(scores.mean()), "observed_rate": float(y.mean()),
            "mean_absolute_bin_gap_unweighted": float(np.abs(fraction - predicted).mean()),
            "bin_gaps_observed_minus_predicted": (fraction - predicted).tolist(),
            "top_10pct_churn_capture": capture_at_capacity(y, scores.to_numpy(), .10),
            "top_20pct_churn_capture": capture_at_capacity(y, scores.to_numpy(), .20),
        }
    (OUTPUT / "metrics/development_reliability_and_gain.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).T.drop(columns="bin_gaps_observed_minus_predicted").to_string())


if __name__ == "__main__":
    main()
