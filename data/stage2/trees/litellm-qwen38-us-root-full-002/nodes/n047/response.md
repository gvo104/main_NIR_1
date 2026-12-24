

```python
"""
Year-over-year ratio adjustment for long-lag seasonal forecasting.

Mechanism:
- When target_end_date is within ~3 weeks (<=21 days) of the latest released observation:
  a. Check for geometric (multiplicative) growth in the last m=6 values.
  b. If growth detected (at least 3 of last 4 values strictly increasing, at least 3
     valid ratios, geometric mean of last 3 ratios > 1.1), use a damped geometric
     ratio model: effective = 1 + 0.7*(geo_ratio - 1), prediction = latest * effective^(lag/7).
  c. Otherwise, fall back to damped linear trend.
- When target_lag_days > 21 (long-lag branch):
  1. Compute seasonal_anchor: the 52-week-prior of target_end_date (exact match, then
     +/-7 day window, then 4-week median fallback).
  2. Find the 52-week-prior of the latest observation date in history.
  3. If found and its value > 0, compute ratio = latest_val / prior_of_latest.
  4. If ratio is finite and between 0.3 and 3.0, prediction = seasonal_anchor * ratio.
  5. Fallback: if the 52-week-prior of the latest observation is not found, is zero,
     or the ratio is outside [0.3, 3.0], use the raw seasonal_anchor.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def find_52wk_prior(df, target_date):
    """Find the value at target_date - 52 weeks in df.
    Returns (value, found) where found is True if a match was found.
    """
    anchor_date = target_date - timedelta(weeks=52)

    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"]), True

    day_diff = (df["date"] - anchor_date).dt.days.abs()
    candidates = df[day_diff <= 7]
    if not candidates.empty:
        best_idx = day_diff[candidates.index].idxmin()
        return float(df.loc[best_idx, "admissions"]), True

    lower = target_date - timedelta(weeks=56)
    upper = target_date - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median()), True

    return None, False


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"] == latest_date, "admissions"].iloc[0])
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 21:
            # Short-lag branch
            m = min(6, max(3, len(df)))
            m = min(m, len(df))
            recent = df.tail(m).reset_index(drop=True)

            if len(recent) < 2:
                prediction = latest_val
            else:
                y = recent["admissions"].values.astype(float)
                use_geometric = False

                if all(v > 0 for v in y):
                    ratios = []
                    for i in range(1, len(y)):
                        if y[i - 1] > 0:
                            ratios.append(y[i] / y[i - 1])

                    if len(ratios) >= 3:
                        last4 = y[-4:] if len(y) >= 4 else y
                        increases = sum(
                            1 for i in range(1, len(last4)) if last4[i] > last4[i - 1]
                        )

                        last3_ratios = ratios[-3:]
                        geo_mean = float(np.prod(last3_ratios) ** (1.0 / 3.0))

                        if increases >= 3 and geo_mean > 1.1:
                            use_geometric = True

                if use_geometric:
                    last3_ratios = ratios[-3:]
                    geo_ratio = float(np.prod(last3_ratios) ** (1.0 / 3.0))
                    effective = 1.0 + 0.7 * (geo_ratio - 1.0)
                    prediction = latest_val * (effective ** (target_lag_days / 7.0))
                    if not np.isfinite(prediction) or prediction < 0:
                        prediction = latest_val
                else:
                    x = ((recent["date"] - latest_date).dt.days / 7.0).values
                    x_mean = x.mean()
                    y_mean = y.mean()
                    Sxx = ((x - x_mean) ** 2).sum()
                    Sxy = ((x - x_mean) * (y - y_mean)).sum()

                    if Sxx == 0:
                        prediction = latest_val
                    else:
                        slope = Sxy / Sxx
                        prediction = latest_val + 0.5 * slope * (target_lag_days / 7.0)
                        if not np.isfinite(prediction):
                            prediction = latest_val
        else:
            # Long-lag branch: seasonal anchor with YoY ratio adjustment
            seasonal_anchor, anchor_found = find_52wk_prior(df, target_end_date)

            if not anchor_found:
                prediction = latest_val
            else:
                # Try to compute YoY ratio from the latest observation
                prior_of_latest, prior_found = find_52wk_prior(df, latest_date)

                if prior_found and prior_of_latest > 0:
                    ratio = latest_val / prior_of_latest
                    if np.isfinite(ratio) and 0.3 <= ratio <= 3.0:
                        prediction = seasonal_anchor * ratio
                    else:
                        prediction = seasonal_anchor
                else:
                    prediction = seasonal_anchor

    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```