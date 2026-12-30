"""
Holt-Winters additive seasonal exponential smoothing for weekly Florida
influenza hospital admissions forecasting.

Mechanism:
- If gap <= 60 days AND we have >= 104 observations (2 full seasonal cycles):
  - Fit statsmodels ExponentialSmoothing with trend='add', seasonal='add',
    seasonal_periods=52, initialization_method='estimated' on the admissions
    series.
  - Compute h = max(1, round(gap / 7)) as the number of weekly steps ahead.
  - Call fitted.forecast(h) and take the last element (value at step h).
- If gap > 60 days: use annual analogue logic (closest observation to
  target_end_date - 364 days within 14 days; fallback to median).
- Fallback: if HW fit raises an exception or produces non-finite values,
  or if fewer than 104 rows, use the parent's seasonal ratio logic
  (last_value * row_b / row_a where row_a is closest to last_date - 364
  and row_b is closest to target_end_date - 364, both within 14 days).

Applicability: The HW model captures level, trend, and 52-week seasonality
simultaneously using all available data, rather than scaling a single point
by a single ratio. This should be more robust for short-horizon forecasts
where the seasonal pattern is well-established across multiple cycles.

No material deviation from the planner direction. The only clarification is
that statsmodels forecast(h) returns an array of h values (steps 1..h), so
we take the last element to get the value at step h.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest(df, target_date, max_diff_days=14):
    """Find the row index in df whose date is closest to target_date within max_diff_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_diff_days:
        return idx
    return None


def seasonal_ratio_fallback(df, last_date, last_value, target_end_date):
    """Parent's seasonal ratio logic for short-lag origins."""
    row_a_target = last_date - pd.Timedelta(days=364)
    row_b_target = target_end_date - pd.Timedelta(days=364)

    idx_a = find_closest(df, row_a_target, max_diff_days=14)
    idx_b = find_closest(df, row_b_target, max_diff_days=14)

    if idx_a is not None and idx_b is not None:
        row_a_value = float(df.iloc[idx_a]["admissions"])
        row_b_value = float(df.iloc[idx_b]["admissions"])
        if row_a_value > 0:
            ratio = row_b_value / row_a_value
            return last_value * ratio
        else:
            return last_value
    else:
        return last_value


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])
    n_obs = len(df)

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: try Holt-Winters first
        prediction = None

        # Only use HW if we have at least 2 full seasonal cycles
        if n_obs >= 104:
            try:
                h = max(1, int(round(gap / 7)))
                series = df["admissions"].values.astype(float)

                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                fcst_array = fitted.forecast(h)

                # Take the value at step h (last element of the forecast array)
                prediction = float(fcst_array[-1])

                if not np.isfinite(prediction):
                    prediction = None
            except Exception:
                prediction = None

        # Fallback to seasonal ratio if HW didn't produce a valid result
        if prediction is None:
            prediction = seasonal_ratio_fallback(
                df, last_date, last_value, target_end_date
            )
    else:
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        idx = find_closest(df, analogue_target, max_diff_days=14)

        if idx is not None:
            prediction = float(df.iloc[idx]["admissions"])
        else:
            prediction = float(np.median(df["admissions"].values))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
