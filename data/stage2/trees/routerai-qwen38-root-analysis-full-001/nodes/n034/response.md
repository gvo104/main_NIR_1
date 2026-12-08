```python
"""
Single most-recent year-over-year seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference S_target for the target week (target_end_date - 364 days)
  using nearest-observation search within ±14 days (expanding to ±28 if needed).
- For short-lag origins (h <= 4 weeks): takes the single most recent observation,
  computes its 52-week-prior reference (obs_date - 364 days) using the same
  nearest-value search, computes ratio = obs_value / ref_value, clips to [0.3, 3.0],
  and sets prediction = S_target * ratio.
- For long-lag origins (h > 4 weeks): uses S_target directly (pure seasonal naive).

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and a valid 52-week-prior reference exists in the history.
- The single-ratio mechanism captures the dominant seasonal signal without
  dilution from older observations that may reflect different seasonal phases.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in target month ± 1 month.
3. If that subset is empty, use overall mean.
4. If ref_value for the last observation is not found or is zero, fall back to S_target.
5. If S_target is zero or not found, use overall mean.
6. Ensure prediction is finite and nonnegative.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        h = (target_end_date - last_obs_date).days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: single most recent YoY ratio
                obs_date = last_obs_date
                obs_value = last_obs_value

                # 52-week-prior reference date
                ref_date = obs_date - pd.Timedelta(days=364)
                ref_value = find_nearest_value(df, ref_date, window_days=14)

                if ref_value is not None and ref_value > 0:
                    ratio = obs_value / ref_value
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    prediction = S_target * ratio
                else:
                    # ref_value not found or zero: fall back to S_target
                    prediction = S_target
            else:
                # Long-lag: pure seasonal naive
                prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,
                target_month,
                (target_month % 12) + 1,
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```