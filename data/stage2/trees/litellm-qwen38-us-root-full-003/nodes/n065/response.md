

```python
#!/usr/bin/env python3
"""
Long-lag multi-week geometric-damped YoY scale for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Seasonal ratio adjustment (preserved from parent).
  prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
  where obs_a = closest to (target_end_date - 364 days),
        obs_b = closest to (last_obs_date - 364 days).
  If obs_b_admissions == 0, fallback to last_obs_admissions.

- Long-lag regime (gap_days > 28): Annual analogue with multi-week geometric-damped YoY scale.
  base = observation closest to (target_end_date - 364 days), if within 28 days.

  Multi-week YoY ratio:
  - Take the last k = min(6, n) rows.
  - For each row i, find the row closest to (date_i - 364d) within 28 days.
  - Collect pairs where the prior-year match exists and has admissions > 0.
  - If count >= 3: ratio = mean(current_values) / mean(prior_values).
  - If count < 3: fall back to single-week ratio = last_obs_admissions / prior_admissions
    (where prior is closest to last_obs_date - 364d within 28d); if prior not found or == 0,
    ratio = 1.0.

  scale = ratio ** 0.5, clamped to [0.5, 2.0]. If ratio not finite or <= 0, scale = 1.0.
  prediction = base * scale.
  If base not found (no row within 28 days), prediction = 0.0.

Applicability: The multi-week geometric-damped YoY scale captures level changes between
seasons more robustly than a single-week ratio. Geometric damping (ratio^0.5) provides
a natural compression that is less aggressive than linear damping for large ratios while
still allowing substantial scaling when seasons differ markedly. The wider [0.5, 2.0]
clamp accommodates both milder and more severe seasons.

Deviation from parent: The long-lag branch now uses a multi-week average YoY ratio with
geometric damping (ratio^0.5) and a wider [0.5, 2.0] clamp instead of a single-week ratio
with 0.25 linear damping and a tight [0.80, 1.25] clamp. This produces a more accurate
scale when the current season is markedly more (or less) severe than last year.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue with multi-week geometric-damped YoY scale
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                base = float(history["admissions"].iloc[idx])

                # Compute multi-week YoY ratio
                k = min(6, n)
                last_k = history.iloc[-k:]

                current_values = []
                prior_values = []

                for i in range(len(last_k)):
                    row_date = last_k["date"].iloc[i]
                    row_admissions = float(last_k["admissions"].iloc[i])
                    prior_target = row_date - pd.Timedelta(days=364)
                    diffs_prior = (history["date"] - prior_target).abs()
                    idx_prior = diffs_prior.idxmin()
                    min_diff_prior = diffs_prior.iloc[idx_prior]

                    if min_diff_prior <= pd.Timedelta(days=28):
                        prior_adm = float(history["admissions"].iloc[idx_prior])
                        if prior_adm > 0:
                            current_values.append(row_admissions)
                            prior_values.append(prior_adm)

                if len(current_values) >= 3:
                    ratio = np.mean(current_values) / np.mean(prior_values)
                else:
                    # Fallback to single-week ratio
                    prior_date = last_obs_date - pd.Timedelta(days=364)
                    diffs_prior = (history["date"] - prior_date).abs()
                    idx_prior = diffs_prior.idxmin()
                    min_diff_prior = diffs_prior.iloc[idx_prior]

                    if (
                        min_diff_prior <= pd.Timedelta(days=28)
                        and float(history["admissions"].iloc[idx_prior]) > 0
                    ):
                        prior_admissions = float(history["admissions"].iloc[idx_prior])
                        ratio = last_obs_admissions / prior_admissions
                    else:
                        ratio = 1.0

                if np.isfinite(ratio) and ratio > 0:
                    scale = ratio ** 0.5
                    scale = float(np.clip(scale, 0.5, 2.0))
                else:
                    scale = 1.0

                prediction = base * scale
            else:
                prediction = 0.0
        else:
            # Short-lag: seasonal ratio adjustment (preserved from parent)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            if obs_b_admissions > 0:
                prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
            else:
                prediction = last_obs_admissions

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```