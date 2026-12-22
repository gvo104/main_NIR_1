

```python
"""
Recency-weighted multi-week seasonal ratio for short-lag influenza forecasting.

Mechanism:
  - If gap between last observed date and target_end_date <= 28 days (short-lag branch):
    1. anchor = admissions value closest to target_end_date - 364 days
    2. For each of the last up to 8 rows (d_i, y_i):
       a. Find closest history date to d_i - 364 days; get y_ly
       b. If y_ly > 0: r_i = y_i / y_ly, clipped to [0.25, 4.0]
       c. age_weeks = (last_date - d_i).days / 7
       d. w_i = exp(-age_weeks / 2.0) * min(y_ly, 100.0) / 100.0
    3. If valid ratios exist and fewer than 3, add prior ratio 1.0 with weight 0.25
    4. Weighted median: sort by ratio, accumulate weights, select first ratio
       where cumulative weight >= 0.5 * total weight
    5. If no valid ratio, ratio = 1.0
    6. seasonal_pred = anchor * ratio (or last_val if anchor <= 0)
    7. prediction = sqrt(max(seasonal_pred, 0) * max(last_val, 1))
  - If gap > 28 days (long-lag branch): seasonal naive (value closest to
    target_end_date - 364 days).

Applicability:
  - Short gaps (<= 28 days): Uses a pool of up to 8 week-over-year ratios with
    recency and denominator weights. The recency weight (half-life ~2 weeks)
    ensures recent ratios dominate, while the denominator weight (min(y_ly,100)/100)
    gives more influence to ratios computed from larger last-year counts (more
    reliable). The 1.0 prior is only added when fewer than 3 valid ratios exist,
    preventing over-shrinkage when the current season has a clear trend.
  - Long gaps (> 28 days): Falls back to seasonal naive.

Deviation from parent: Replaces the fixed [last_ratio, 1.0, prev_ratio] median
with a weighted median of up to 8 ratios, where the 1.0 prior is conditional
(fewer than 3 valid ratios) rather than always present. This retains the current
season's scale better when last-year denominators are moderate or small.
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

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: recency-weighted multi-week seasonal ratio
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find anchor: admissions closest to target_end_date - 364 days
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        anchor = float(df["admissions"].iloc[idx_seasonal])

        # For each of the last up to 8 rows, compute year-over-year ratio
        n_rows = min(8, len(df))
        recent_df = df.iloc[-n_rows:].reset_index(drop=True)

        ratios = []
        weights = []

        for i in range(len(recent_df)):
            d_i = recent_df["date"].iloc[i]
            y_i = float(recent_df["admissions"].iloc[i])

            # Find closest history date to d_i - 364 days
            target_ly = d_i - pd.Timedelta(days=364)
            diffs_ly = (df["date"] - target_ly).abs()
            idx_ly = diffs_ly.idxmin()
            y_ly = float(df["admissions"].iloc[idx_ly])

            if y_ly > 0:
                r_i = y_i / y_ly
                # Clip ratio to [0.25, 4.0]
                r_i = max(0.25, min(4.0, r_i))
                age_weeks = (last_date - d_i).days / 7.0
                w_i = np.exp(-age_weeks / 2.0) * min(y_ly, 100.0) / 100.0
                ratios.append(r_i)
                weights.append(w_i)

        # If valid ratios exist and fewer than 3, add prior ratio 1.0 with weight 0.25
        if 0 < len(ratios) < 3:
            ratios.append(1.0)
            weights.append(0.25)

        if len(ratios) == 0:
            ratio = 1.0
        else:
            # Weighted median: sort by ratio, accumulate weights,
            # select first ratio where cumulative weight >= 0.5 * total weight
            sorted_idx = np.argsort(ratios)
            sorted_ratios = [ratios[i] for i in sorted_idx]
            sorted_weights = [weights[i] for i in sorted_idx]
            total_weight = sum(sorted_weights)
            cum_weight = 0.0
            ratio = sorted_ratios[-1]  # default to max
            for j in range(len(sorted_ratios)):
                cum_weight += sorted_weights[j]
                if cum_weight >= 0.5 * total_weight:
                    ratio = sorted_ratios[j]
                    break

        # Seasonal prediction
        if anchor > 0:
            seasonal_pred = anchor * ratio
        else:
            seasonal_pred = last_val

        # Geometric mean with persistence
        prediction = np.sqrt(max(seasonal_pred, 0.0) * max(last_val, 1.0))

    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = last_val if np.isfinite(last_val) else 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```