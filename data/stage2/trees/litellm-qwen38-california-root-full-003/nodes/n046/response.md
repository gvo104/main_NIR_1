

```python
"""
Short-lag persistence adjusted by prior-year week-to-week shape.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag):
  (a) base = last admissions value; if NaN, mean of last 4 valid; if none, 0.
  (b) d_last = last_obs_date - 364 days; d_target = target_end_date - 364 days.
  (c) For each anchor date, find nearest history row within 14 days.
      If none within 14 days, linearly interpolate between nearest rows
      before and after (if both exist), otherwise use nearest available row.
  (d) If both anchors found and v_target > 0 and v_last > 0:
        shape = clip(v_target / v_last, 0.5, 2.0)
      Otherwise: shape = 1.0
  (e) prediction = base * sqrt(shape)
  (f) If base is NaN and v_target is valid, use v_target.
  (g) If no valid numeric result, use 0.
- If target_lag_days > 28 (long-lag): retain parent's seasonal-current blend
  (60% seasonal value from 52 weeks ago, 40% mean of last 4 observations).

Applicability: At short lags (<=28 days), the parent simply persists the last
observation, discarding the prior-year seasonal trajectory. This adjustment
scales the persistence by the geometric mean of the prior-year target/current
ratio, capturing expected week-to-week shape changes (e.g., rising flu season).
When the ratio is close to 1 or missing, the adjustment is negligible.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def find_anchor_value(df, anchor_date):
    """
    Find the value at anchor_date from history.
    - If a row exists within 14 days, use its value.
    - Otherwise, linearly interpolate between nearest rows before and after.
    - If only one side exists, use that row's value.
    Returns None if no valid value can be determined.
    """
    date_diff_days = (df["date"] - anchor_date).dt.days.abs()
    closest_idx = date_diff_days.idxmin()
    closest_diff = int(date_diff_days.loc[closest_idx])

    if closest_diff <= 14:
        val = df.loc[closest_idx, "admissions"]
        if pd.notna(val):
            return float(val)
        return None

    # No row within 14 days: try interpolation
    before = df[df["date"] < anchor_date]
    after = df[df["date"] > anchor_date]

    if len(before) > 0 and len(after) > 0:
        row_before = before.iloc[-1]
        row_after = after.iloc[0]
        val_before = row_before["admissions"]
        val_after = row_after["admissions"]

        if pd.notna(val_before) and pd.notna(val_after):
            # Linear interpolation
            t = (anchor_date - row_before["date"]).days / max(
                (row_after["date"] - row_before["date"]).days, 1
            )
            t = np.clip(t, 0.0, 1.0)
            return float(val_before * (1 - t) + val_after * t)
        elif pd.notna(val_before):
            return float(val_before)
        elif pd.notna(val_after):
            return float(val_after)
        return None
    elif len(before) > 0:
        val = before.iloc[-1]["admissions"]
        if pd.notna(val):
            return float(val)
        return None
    elif len(after) > 0:
        val = after.iloc[0]["admissions"]
        if pd.notna(val):
            return float(val)
        return None
    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag between last observation and target
    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28:
        # Short-lag branch: persistence adjusted by prior-year shape

        # (a) Compute base
        last_val = df["admissions"].iloc[-1]
        if pd.notna(last_val):
            base = float(last_val)
        else:
            # Fallback: mean of last 4 valid values
            n_recent = min(4, len(df))
            recent = df["admissions"].iloc[-n_recent:].dropna()
            if len(recent) > 0:
                base = float(recent.mean())
            else:
                base = 0.0

        # (b) Compute anchor dates
        d_last = last_obs_date - timedelta(days=364)
        d_target = target_end_date - timedelta(days=364)

        # (c) Find anchor values
        v_last = find_anchor_value(df, d_last)
        v_target = find_anchor_value(df, d_target)

        # (d) Compute shape
        if (v_last is not None and v_target is not None
                and v_last > 0 and v_target > 0):
            shape = v_target / v_last
            shape = np.clip(shape, 0.5, 2.0)
        else:
            shape = 1.0

        # (e) Prediction
        prediction = base * np.sqrt(shape)

        # (f) If base is effectively 0 due to NaN and v_target is valid, use v_target
        if base == 0.0 and v_target is not None and v_target > 0:
            prediction = v_target

    else:
        # Long-lag branch: retain parent's seasonal-current blend

        # (a) Compute seasonal_val using 52-weeks-ago logic
        target_minus_52w = target_end_date - timedelta(days=364)
        seasonal_val = None

        if len(df) >= 53:
            date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
            closest_idx = date_diff_days.idxmin()
            closest_diff = int(date_diff_days.loc[closest_idx])

            if closest_diff <= 14:
                seasonal_val = float(df.loc[closest_idx, "admissions"])
            else:
                before = df[df["date"] < target_minus_52w]
                after = df[df["date"] > target_minus_52w]

                if len(before) > 0 and len(after) > 0:
                    val_before = float(before.iloc[-1]["admissions"])
                    val_after = float(after.iloc[0]["admissions"])
                    seasonal_val = (val_before + val_after) / 2.0
                elif len(before) > 0:
                    seasonal_val = float(before.iloc[-1]["admissions"])
                elif len(after) > 0:
                    seasonal_val = float(after.iloc[0]["admissions"])
                else:
                    seasonal_val = float(df["admissions"].mean())
        else:
            # Fallback for short history: day-of-year matching with wrap-around
            target_doy = target_end_date.dayofyear
            df_doy = df["date"].dt.dayofyear
            doy_diff = (df_doy - target_doy).abs()
            doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

            mask = doy_diff_wrapped <= 10
            if mask.sum() > 0:
                seasonal_val = float(df.loc[mask, "admissions"].mean())
            else:
                seasonal_val = float(df["admissions"].mean())

        # (b) Compute current_level = mean of last min(4, len(df)) observations
        n_recent = min(4, len(df))
        recent_vals = df["admissions"].iloc[-n_recent:]
        valid_recent = recent_vals.dropna()

        if len(valid_recent) >= 1:
            current_level = float(valid_recent.mean())
        else:
            current_level = None

        # (c) Blend
        if seasonal_val is not None and current_level is not None:
            prediction = 0.6 * seasonal_val + 0.4 * current_level
        elif seasonal_val is not None:
            prediction = seasonal_val
        elif current_level is not None:
            prediction = current_level
        else:
            prediction = 0.0

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```