

```python
"""
Year-to-year scaled annual analogue for long-lag Florida influenza
hospital admissions forecasting.

Mechanism:
- If gap <= 60 days AND we have >= 104 observations (2 full seasonal cycles):
  - Fit statsmodels ExponentialSmoothing with trend='add', seasonal='add',
    seasonal_periods=52, initialization_method='estimated'.
  - Compute h = max(1, round(gap / 7)) as the number of weekly steps ahead.
  - Call fitted.forecast(h) and take the last element.
  - Fallback to seasonal ratio logic if HW fails.
- If gap > 60 days (long-lag branch, the key modification):
  a. Find analogue_idx: closest observation to (target_end_date - 364 days)
     within 14 days.
  b. Find ref_idx: closest observation to (last_date - 364 days) within 14 days.
  c. If both found and value at ref_idx > 0:
     - ratio = last_value / value_at_ref_idx
     - damped_ratio = ratio ** 0.5
     - prediction = value_at_analogue_idx * damped_ratio
  d. Else: prediction = value_at_analogue_idx (raw annual analogue).
  e. If analogue_idx not found: prediction = median of all admissions.
- Clamp: prediction = max(0.0, prediction).

Applicability: For long-lag origins (gap > 60 days), the raw annual analogue
ignores the current season's relative intensity. Scaling the analogue by the
square root of the year-to-year ratio at the last observed week partially
accounts for a stronger or weaker current season. The square root provides
a damped adjustment that avoids overreacting to a single observation.

No material deviation from the planner direction.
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
    """Seasonal ratio logic for short-lag origins (parent's fallback)."""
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
        # Long lag: year-to-year scaled annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        analogue_idx = find_closest(df, analogue_target, max_diff_days=14)

        if analogue_idx is None:
            # Step e: fallback to median
            prediction = float(np.median(df["admissions"].values))
        else:
            value_at_analogue = float(df.iloc[analogue_idx]["admissions"])

            # Step b: find ref_idx (closest to last_date - 364 days)
            ref_target = last_date - pd.Timedelta(days=364)
            ref_idx = find_closest(df, ref_target, max_diff_days=14)

            if ref_idx is not None:
                value_at_ref = float(df.iloc[ref_idx]["admissions"])
                if value_at_ref > 0:
                    # Step c: scaled analogue
                    ratio = last_value / value_at_ref
                    damped_ratio = ratio ** 0.5
                    prediction = value_at_analogue * damped_ratio
                else:
                    # Step d: raw annual analogue
                    prediction = value_at_analogue
            else:
                # Step d: raw annual analogue
                prediction = value_at_analogue

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```