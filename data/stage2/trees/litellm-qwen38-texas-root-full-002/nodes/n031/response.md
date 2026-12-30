

```python
"""
Long-lag season-scale seasonal forecast for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv; parse dates, sort, keep date <= issue_date.
2. If n=0, write 0.
3. Compute S: observation closest to (target_end_date - 365 days) within 14 days;
   tie-break earlier date (naturally handled by sorted order + argmin).
   If none within 14 days, S = median of last min(12, n) values.
4. Short-lag (lag_days <= 42): parent logic preserved exactly - last min(4,n) rows,
   mean current / mean matched prior-year values; if >= 2 pairs and R in [0.1,10],
   prediction = S*R, else S.
5. Long-lag (lag_days > 42): take last min(12,n) rows; for each (d,v), find closest
   d-365 within 14 days; if p>0 add r=v/p. If >= 4 valid ratios, R = median(r)
   clipped to [0.25, 4], prediction = S*R; otherwise prediction = S.
6. Clamp to finite nonnegative.

Improvement over parent: The parent uses plain seasonal naive (S) for all long-lag
cases, discarding the latest spring level. This version scales S by a clipped median
ratio from the last 12 available weeks to their prior-year equivalents, capturing
persistent season-intensity shifts expected to reduce long-lag MAE.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Compute S: observation closest to (target_end_date - 365 days)
        prior_year_target = target_end_date - pd.Timedelta(days=365)
        date_diffs = (df["date"] - prior_year_target).abs()
        min_idx = int(np.argmin(date_diffs.values))
        min_diff_days = int(date_diffs.values[min_idx].days)

        if min_diff_days <= 14:
            S = float(df["admissions"].iloc[min_idx])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            S = float(df["admissions"].iloc[-k:].median())

        # Compute lag_days
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 42:
            # Short-lag branch: parent logic preserved
            k = min(4, n)
            recent = df.iloc[-k:]

            current_values = []
            prior_year_values = []

            for i in range(len(recent)):
                obs_date = recent["date"].iloc[i]
                obs_value = float(recent["admissions"].iloc[i])
                current_values.append(obs_value)

                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                idx = int(np.argmin(diffs.values))
                diff_days = int(diffs.values[idx].days)

                if diff_days <= 14:
                    prior_year_values.append(float(df["admissions"].iloc[idx]))

            if len(prior_year_values) >= 2:
                mean_current = sum(current_values) / len(current_values)
                mean_prior = sum(prior_year_values) / len(prior_year_values)

                if mean_prior > 0:
                    R = mean_current / mean_prior
                    if math.isfinite(R) and 0.1 <= R <= 10.0:
                        prediction = S * R
                    else:
                        prediction = S
                else:
                    prediction = S
            else:
                prediction = S
        else:
            # Long-lag branch: season-scale
            k = min(12, n)
            recent = df.iloc[-k:]

            ratios = []
            for i in range(len(recent)):
                obs_date = recent["date"].iloc[i]
                obs_value = float(recent["admissions"].iloc[i])

                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                idx = int(np.argmin(diffs.values))
                diff_days = int(diffs.values[idx].days)

                if diff_days <= 14:
                    p_val = float(df["admissions"].iloc[idx])
                    if p_val > 0:
                        ratios.append(obs_value / p_val)

            if len(ratios) >= 4:
                R = float(np.median(ratios))
                R = max(0.25, min(4.0, R))
                prediction = S * R
            else:
                prediction = S

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```