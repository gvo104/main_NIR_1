```python
#!/usr/bin/env python3
"""
Persistence for short-lag origins with season-intensity ratio scaling for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 4): Use persistence,
  i.e., prediction = last observed admissions value. This replaces the parent's
  linear trend extrapolation which was found to add noise relative to the simple
  last-value forecast at 2-week lead times.
- For long-lag origins (target_lag_days > 14) with sufficient history (n_rows >= 55):
  1. Find the annual analogue A (closest observation to target_end_date - 364 days).
  2. Compute season-intensity ratio: for each of the last 12 observations, find
     the observation closest to (date - 364 days). If found within 4 days and
     value > 0, compute ratio = current / prior. Collect all valid ratios.
  3. If at least 3 valid ratios exist: ratio = clip(median(ratios), 0.5, 3.0).
     Prediction = A * ratio.
  4. If fewer than 3 valid ratios: fall back to A (unscaled annual analogue).
- Fallbacks: n_rows == 0 -> 0.0; n_rows < 4 -> last value;
  4 <= n_rows < 55 with long lag -> median.

Applicability: Persistence is a stable predictor when the target is close to the
last observation (short lag). The linear trend fitted to 4-6 noisy weekly points
was found to degrade performance (n000 MAE 6332.71 vs n005 MAE 6353.98). The
long-lag branch retains the season-intensity ratio scaling to handle inter-seasonal
intensity variation.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 14 and n_rows >= 4:
            # Short-lag: persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        elif n_rows < 4:
            # Fallback: too few rows for any meaningful forecast
            prediction = float(df["admissions"].iloc[-1])
        elif n_rows < 55:
            # Long-lag but insufficient history for annual analogue
            prediction = float(df["admissions"].median())
        else:
            # Long-lag with sufficient history: season-intensity ratio scaling
            # Step 1: Find annual analogue A (closest observation to target - 364 days)
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx_a = date_diffs.idxmin()
            A = float(df.loc[idx_a, "admissions"])

            # Step 2: Compute season-intensity ratio from last 12 observations
            n_ratio_window = min(12, n_rows)
            recent = df.tail(n_ratio_window)

            ratios = []
            for _, row in recent.iterrows():
                d = row["date"]
                target_prior = d - pd.Timedelta(days=364)
                # Find closest observation to target_prior
                diffs = (df["date"] - target_prior).abs()
                idx_closest = diffs.idxmin()
                min_diff = diffs.min()
                # Require within 4 days to ensure correct week matching
                if min_diff <= pd.Timedelta(days=4):
                    prior_val = float(df.loc[idx_closest, "admissions"])
                    curr_val = float(row["admissions"])
                    if prior_val > 0:
                        ratios.append(curr_val / prior_val)

            # Step 3: Apply ratio scaling
            if len(ratios) >= 3:
                ratio = float(np.clip(np.median(ratios), 0.5, 3.0))
                prediction = A * ratio
            else:
                # Fewer than 3 valid ratios: fall back to unscaled annual analogue
                prediction = A

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```