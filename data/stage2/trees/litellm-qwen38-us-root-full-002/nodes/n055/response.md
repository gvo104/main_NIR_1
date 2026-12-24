

```python
"""
Spring-intensity-scaled seasonal anchor for long-lag origins.

Mechanism:
- For long-lag origins (gap_days > 21):
  1. Compute seasonal_anchor (nearest value to target-52w, or median of 48-56w window, or last value, or 0).
  2. Identify this year's spring window: the last 8 rows of available history.
     Compute spring_this = median of admissions in that window.
  3. Identify last year's spring window: for each date in the spring window,
     find the nearest observation within 7 days of (date - 52 weeks).
     Compute spring_ly = median of those values.
  4. If spring_ly > 0, compute spring_scale = spring_this / spring_ly.
     Apply damped transfer: damped_scale = 1 + 0.3 * (spring_scale - 1).
  5. Forecast = seasonal_anchor * damped_scale.
  6. If spring_scale is non-finite or spring_ly <= 0, use raw seasonal_anchor.
  7. Clamp to nonnegative.
- For short-lag origins (0 < gap_days <= 21), use the parent's seasonal shape ratio
  with damped trend fallback, then seasonal anchor fallback.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.

Deviation from parent: Replaced the raw seasonal anchor for long-lag origins with
a spring-intensity-scaled version. The year-over-year spring intensity ratio
provides a signal about relative flu season strength that the parent discards
entirely for long-lag cases.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value for the row nearest to target_date within max_days."""
    if df.empty:
        return None
    diff = (df["date"] - target_date).dt.days.abs()
    near_mask = diff <= max_days
    if not near_mask.any():
        return None
    nearest_idx = diff[near_mask].idxmin()
    return float(df.loc[nearest_idx, "admissions"])


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor: value near target - 52 weeks."""
    anchor_date = target - timedelta(weeks=52)

    # Exact match
    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target - 56 weeks and target - 48 weeks
    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    # Last value
    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


def compute_damped_trend(df, last_date, last_y, gap_days):
    """Compute damped linear trend from last up to 4 recent rows. Returns None if preconditions fail."""
    cutoff = last_date - timedelta(days=35)
    recent = df[df["date"] >= cutoff]

    if len(recent) < 3:
        return None

    recent_tail = recent.tail(4).reset_index(drop=True)

    slopes = []
    for i in range(1, len(recent_tail)):
        delta_days = (recent_tail.loc[i, "date"] - recent_tail.loc[i - 1, "date"]).days
        if delta_days > 0:
            y_curr = float(recent_tail.loc[i, "admissions"])
            y_prev = float(recent_tail.loc[i - 1, "admissions"])
            slope_i = (y_curr - y_prev) / (delta_days / 7.0)
            slopes.append(slope_i)

    if not slopes:
        return None

    s = float(np.median(slopes))
    if not np.isfinite(s) or s <= 0:
        return None

    p = last_y + 0.5 * s * (gap_days / 7.0)
    if not np.isfinite(p) or p < 0:
        return None

    return p


def compute_spring_scaled_anchor(df, target):
    """Compute spring-intensity-scaled seasonal anchor for long-lag origins."""
    seasonal_anchor = compute_seasonal_anchor(df, target)

    # Need at least 8 rows for the spring window
    if len(df) < 8:
        return seasonal_anchor

    # This year's spring window: last 8 rows
    spring_window = df.tail(8)
    spring_this = float(spring_window["admissions"].median())

    # Last year's spring window: for each date, find nearest within 7 days of date - 52 weeks
    ly_values = []
    for _, row in spring_window.iterrows():
        ly_date = row["date"] - timedelta(weeks=52)
        val = find_nearest_value(df, ly_date, max_days=7)
        if val is not None:
            ly_values.append(val)

    if not ly_values:
        return seasonal_anchor

    spring_ly = float(np.median(ly_values))

    if spring_ly <= 0 or not np.isfinite(spring_ly):
        return seasonal_anchor

    spring_scale = spring_this / spring_ly
    if not np.isfinite(spring_scale) or spring_scale < 0:
        return seasonal_anchor

    damped_scale = 1.0 + 0.3 * (spring_scale - 1.0)

    forecast = seasonal_anchor * damped_scale
    if not np.isfinite(forecast) or forecast < 0:
        return seasonal_anchor

    return forecast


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

        prediction = None

        # Short-lag branch: try seasonal shape ratio first, then damped trend
        if 0 < gap_days <= 21:
            # Seasonal shape ratio
            ly_current_date = last_date - timedelta(weeks=52)
            ly_target_date = target - timedelta(weeks=52)

            ly_current_val = find_nearest_value(df, ly_current_date, max_days=7)
            ly_target_val = find_nearest_value(df, ly_target_date, max_days=7)

            if (
                ly_current_val is not None
                and ly_target_val is not None
                and ly_current_val > 0
            ):
                ratio = ly_target_val / ly_current_val
                if np.isfinite(ratio) and ratio >= 0:
                    p = last_y * ratio
                    if np.isfinite(p) and p >= 0:
                        prediction = p

            # Fallback: damped trend
            if prediction is None:
                prediction = compute_damped_trend(df, last_date, last_y, gap_days)

        # Long-lag branch: spring-intensity-scaled seasonal anchor
        if prediction is None and gap_days > 21:
            prediction = compute_spring_scaled_anchor(df, target)

        # All fallbacks failed: seasonal anchor
        if prediction is None:
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```