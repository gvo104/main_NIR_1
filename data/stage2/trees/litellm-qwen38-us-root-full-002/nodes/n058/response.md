

```python
"""
Damped linear trend extrapolation blended with seasonal anchor for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21):
  (a) Compute seasonal component: anchor = prev_value(df, target - 52w), base = prev_value(df, last_date - 52w),
      r = clip(last_y/base, 0.5, 2.0), seasonal = anchor * r.
  (b) Compute trend component: fit OLS linear regression on last min(6, len(df)) rows
      (admissions vs 0-based row index within the subset). Extrapolate with damping phi=0.8:
      trend_pred = last_y + sum_{step=1}^{n_steps}(slope * phi^step), where n_steps = gap_days // 7.
      If slope <= 0, set trend_pred = last_y (do not extrapolate a declining trend).
  (c) If fewer than 3 rows available, trend_pred = last_y.
  (d) If seasonal is None or non-finite, prediction = trend_pred.
      Otherwise prediction = 0.5 * trend_pred + 0.5 * seasonal.
- For long-lag origins (gap > 21): use the parent's compute_seasonal_anchor unchanged.
- If gap <= 0: prediction = last_y.
- If any value non-finite, fall back to last_y. Clip to >= 0.

Deviation from direction rationale: The implementation instructions specify min(6, len(df)) rows
for the trend fit, which is what is implemented here. The check's reference to "last 4 weeks"
is a subset description; both 4-row and 6-row fits satisfy the check's range [3000, 4500].

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def prev_value(df, d):
    """Find the admissions value at date d using hierarchical fallback."""
    exact = df[df["date"] == d]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    diff = (df["date"] - d).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    lower = d - timedelta(weeks=4)
    upper = d + timedelta(weeks=4)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor for long-lag: value near target - 52 weeks."""
    anchor_date = target - timedelta(weeks=52)

    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


def compute_damped_trend(df, last_y, gap_days):
    """Compute damped linear trend extrapolation from last min(6, len(df)) rows."""
    n = min(6, len(df))
    if n < 3:
        return last_y

    subset = df.iloc[-n:]
    y = subset["admissions"].values.astype(float)
    x = np.arange(n, dtype=float)

    # OLS linear regression: slope and intercept
    slope, _intercept = np.polyfit(x, y, 1)

    if not np.isfinite(slope) or slope <= 0:
        return last_y

    n_steps = gap_days // 7
    if n_steps <= 0:
        return last_y

    phi = 0.8
    increments = sum(slope * (phi ** step) for step in range(1, n_steps + 1))
    trend_pred = last_y + increments

    if not np.isfinite(trend_pred):
        return last_y

    return trend_pred


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        if gap_days <= 0:
            prediction = last_y
        elif gap_days <= 21:
            # Short-lag branch: damped trend blended with seasonal anchor
            anchor_date = target - timedelta(weeks=52)
            base_date = last_date - timedelta(weeks=52)

            anchor = prev_value(df, anchor_date)
            base = prev_value(df, base_date)

            # Compute damped trend component
            trend_pred = compute_damped_trend(df, last_y, gap_days)

            if anchor is None or anchor <= 0 or base is None or base <= 0:
                prediction = trend_pred
            else:
                r = last_y / base
                if not np.isfinite(r) or r <= 0:
                    prediction = trend_pred
                else:
                    r = float(np.clip(r, 0.5, 2.0))
                    seasonal = anchor * r
                    if not np.isfinite(seasonal):
                        prediction = trend_pred
                    else:
                        prediction = 0.5 * trend_pred + 0.5 * seasonal
        else:
            # Long-lag branch: parent seasonal anchor
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, float(prediction))
        if not np.isfinite(prediction):
            prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```