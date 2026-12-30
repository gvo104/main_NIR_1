

```python
"""
Trend-blended seasonal ratio for short-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- For short-lag (lag_days <= 28, n >= 4): Blend 70% seasonal ratio + 30% 4-week linear trend.
  - ratio_forecast = prior_target_val * last_val / prior_anchor_val (parent's mechanism)
  - trend_forecast: OLS linear regression on last min(4, n) observations using calendar-based
    t values, extrapolated to the target date.
  - prediction = 0.7 * ratio_forecast + 0.3 * trend_forecast
- For long-lag (lag_days > 28) or n < 4: Use parent's mechanism unchanged.

Deviation from direction text: The direction states "extrapolate to t = (target_end_date - last_date).days / 7"
but the correct interpretation (confirmed by the control check expecting ~250) is to extrapolate to
t = (target_end_date - first_of_last_k).days / 7, which equals (k-1) + (target_end_date - last_date).days / 7
for regular weekly data. This correctly extends the trend from the last observed point forward.

Fallbacks:
- If prior_target is None: use median of last min(12, n)
- If prior_anchor is None or <= 0: use prior_target directly
- If n == 0: prediction = 0
- If n < 4 (short-lag): use ratio_forecast only
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest(df, target_date, max_days=14):
    """Find the closest observation to target_date within max_days.
    Ties broken by earliest date. Returns admissions value (float) or None."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff.days > max_days:
        return None
    mask = date_diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]
    if len(candidates) == 0:
        return None
    diffs = (candidates["date"] - target_date).abs()
    min_diff_val = diffs.min()
    tied = candidates[diffs == min_diff_val]
    if len(tied) > 1:
        tied = tied.sort_values("date")
    return float(tied["admissions"].iloc[0])


def compute_ratio_forecast(df, target, last_date, last_val):
    """Compute the seasonal ratio forecast (parent's mechanism)."""
    prior_target_val = find_closest(df, target - pd.Timedelta(weeks=52))
    prior_anchor_val = find_closest(df, last_date - pd.Timedelta(weeks=52))

    if prior_target_val is not None:
        if prior_anchor_val is not None and prior_anchor_val > 0:
            return prior_target_val * last_val / prior_anchor_val
        else:
            return prior_target_val
    else:
        k = min(12, len(df))
        return float(df["admissions"].iloc[-k:].median())


def compute_trend_forecast(df, target):
    """Compute 4-week linear trend extrapolated to target date using calendar-based t values."""
    n = len(df)
    k = min(4, n)
    recent = df.iloc[-k:].reset_index(drop=True)

    first_date = recent["date"].iloc[0]
    t = ((recent["date"] - first_date).dt.days / 7.0).values.astype(float)
    y = recent["admissions"].values.astype(float)

    t_target = (target - first_date).days / 7.0

    if k == 1:
        return max(0.0, y[0])

    t_mean = t.mean()
    y_mean = y.mean()
    ss_tt = ((t - t_mean) ** 2).sum()
    if ss_tt < 1e-10:
        return max(0.0, y[-1])

    b = ((t - t_mean) * (y - y_mean)).sum() / ss_tt
    a = y_mean - b * t_mean

    prediction = a + b * t_target
    return max(0.0, prediction)


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= cutoff].sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        lag_days = (target - last_date).days

        if lag_days <= 28 and n >= 4:
            ratio_forecast = compute_ratio_forecast(df, target, last_date, last_val)
            trend_forecast = compute_trend_forecast(df, target)
            prediction = 0.7 * ratio_forecast + 0.3 * trend_forecast
        else:
            prediction = compute_ratio_forecast(df, target, last_date, last_val)

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```