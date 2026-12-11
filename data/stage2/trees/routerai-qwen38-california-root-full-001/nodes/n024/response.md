```python
"""
Linear trend extrapolation for short-lag origins in weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: take the last min(6, len(df)) rows. Assign x = 0, 1, ..., n-1
  and y = admissions. Fit a linear regression (np.polyfit degree 1) to get slope
  and intercept. Compute x_target = (target_end_date - first_selected_date).days / 7.0.
  prediction = slope * x_target + intercept, clamped to max(0, prediction).
  If n < 2, fall back to the last observation value.
- If gap_days > 28: use seasonal median logic (cand = target_end_date - 364d,
  median of rows within ±14d, fallback to ±28d, then overall median).

Applicability: For short-lag origins (gap <= 28 days), recent trend direction
provides signal beyond the single last observation. During rising or falling phases
of the flu season, linear extrapolation to target_end_date reduces MAE versus pure
persistence. For long-lag origins (gap > 28 days), the prior-year same-week window
provides a seasonally relevant baseline.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Linear trend extrapolation
            n_window = min(6, len(df))
            if n_window < 2:
                prediction = last_obs_val
            else:
                window = df.iloc[-n_window:].reset_index(drop=True)
                x = np.arange(n_window, dtype=np.float64)
                y = window["admissions"].values.astype(np.float64)
                first_selected_date = window.iloc[0]["date"]

                # Fit linear regression
                slope, intercept = np.polyfit(x, y, 1)

                # Compute target x in weeks from first selected date
                x_target = (target_end_date - first_selected_date).days / 7.0

                prediction = slope * x_target + intercept
                prediction = max(0.0, prediction)
        else:
            # Prior-year analogue with median aggregation over ±14 day window
            cand = target_end_date - pd.Timedelta(days=364)

            # Find all rows within ±14 days of cand
            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)
            candidates = df[mask_14]

            if len(candidates) >= 2:
                prediction = float(candidates["admissions"].median())
            elif len(candidates) == 1:
                prediction = float(candidates.iloc[0]["admissions"])
            else:
                # Fallback 1: median of rows within 28 days of cand
                mask_28 = (df["date"] - cand).abs() <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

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