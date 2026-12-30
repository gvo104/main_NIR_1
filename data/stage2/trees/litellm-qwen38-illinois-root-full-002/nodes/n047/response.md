

```python
"""
Multi-year calendar-week median for long-lag, with damped seasonal-ratio short-lag.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28 (short-lag branch, unchanged from parent):
      Compute prior-year two-week growth ratio (base/anchor), clip to [0.5, 2.0],
      apply damped adjustment to last_value. Fallback to momentum if ratio unavailable.
  - If target_lag_days > 28 (long-lag branch, new multi-year mechanism):
      1. Compute day-of-year of target_end_date.
      2. For each year present in the history, construct the same day-of-year date
         in that year (clamping Feb 29 overflow to Dec 31 for non-leap years).
      3. Find the observation closest to that date within ±10 days.
      4. Collect all matched values across years.
      5. If >= 2 values: prediction = median of those values.
         If exactly 1: prediction = that value.
         If 0: fallback to median of observations in target month ±1 month;
               if still empty, prediction = 0.0.
  - If history is empty: prediction = 0.

Rationale:
  The parent's long-lag branch selects only the single closest observation to
  target_end_date - 365d, discarding same-calendar-week observations from earlier
  years that are present in the history. By aggregating across all available years,
  we reduce variance from a single-year seasonal-naive estimate. With 83 rows
  spanning Oct 2022–Apr 2024, two years of data exist at most fall calendar
  positions, giving a more robust long-lag forecast.

Deviation note:
  The direction specifies ±10 days tolerance (vs parent's ±14). We follow the
  direction's tighter window to ensure the matched observations are truly
  same-calendar-week.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df_dates, df_values, target_date, max_days=14):
    """Find the value at the date closest to target_date within max_days.
    Returns None if no date is within max_days."""
    diffs = (df_dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=max_days):
        return float(df_values[idx])
    return None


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
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch (unchanged from parent)
            last_value = float(df["admissions"].iloc[-1])

            if n_rows >= 2:
                # Try seasonal-ratio adjustment
                base_target = last_obs_date - pd.Timedelta(days=365)
                anchor_target = target_end_date - pd.Timedelta(days=365)

                base_val = find_closest(
                    df["date"], df["admissions"], base_target, max_days=14
                )
                anchor_val = find_closest(
                    df["date"], df["admissions"], anchor_target, max_days=14
                )

                if base_val is not None and anchor_val is not None and base_val > 0:
                    ratio = anchor_val / base_val
                    ratio = np.clip(ratio, 0.5, 2.0)
                    prediction = last_value * (1.0 + 0.5 * (ratio - 1.0))
                else:
                    # Fallback: momentum rule
                    prev_value = float(df["admissions"].iloc[-2])
                    prediction = last_value + 0.3 * (last_value - prev_value)
            else:
                # Only 1 row: pure persistence
                prediction = last_value
        else:
            # Long-lag: multi-year calendar-week median
            target_doy = target_end_date.dayofyear

            # Get all years present in the history
            years = sorted(df["date"].dt.year.unique())

            same_week_values = []
            for year in years:
                # Construct the same day-of-year in this year
                target_in_year = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(
                    days=target_doy - 1
                )
                # Handle overflow (e.g., day 366 in non-leap year → next year Jan 1)
                if target_in_year.year != year:
                    target_in_year = pd.Timestamp(year=year, month=12, day=31)

                # Find closest observation to target_in_year within ±10 days
                date_diffs = (df["date"] - target_in_year).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=10):
                    same_week_values.append(float(df["admissions"].iloc[closest_idx]))

            if len(same_week_values) >= 2:
                prediction = float(np.median(same_week_values))
            elif len(same_week_values) == 1:
                prediction = same_week_values[0]
            else:
                # Fallback: median of observations in target month ±1 month
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = 0.0

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```