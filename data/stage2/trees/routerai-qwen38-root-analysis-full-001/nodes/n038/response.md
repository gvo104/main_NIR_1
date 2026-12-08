```python
"""
Same-season reference for long-lead forecasts of weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Compute lag_days = (target_end_date - last_date).days.
  3. If lag_days <= 28 (short-lead branch):
     a. t52 = target_end_date - 364 days; l52 = last_date - 364 days.
     b. Find nearest observation to t52 (within 14 days) -> y52.
     c. Find nearest observation to l52 (within 14 days) -> ylead.
     d. If both exist and ylead > 0: scale = clip(last_val / ylead, 0.5, 2.0); pred = y52 * scale.
     e. Otherwise: pred = last_val.
  4. If lag_days > 28 (long-lead branch):
     a. t52 = target_end_date - 364 days.
     b. Find nearest observation to t52 within 21 days -> y52.
     c. If found: compute l52 = last_date - 364 days, find nearest observation to l52
        within 21 days -> ylead.
        If ylead exists and ylead > 0: scale = clip(last_val / ylead, 0.5, 2.0); pred = y52 * scale.
        If ylead not found or ylead <= 0: pred = y52.
     d. If y52 not found: pred = last_val (fallback to persistence).
  5. Clamp to max(0, prediction). Write to ./working/prediction.json.

Rationale: For long-lead origins (lag > 28 days), the parent falls back to persistence
(last_val), which uses a stale value from a potentially different season (e.g., April
value used for a November target). This direction uses the observation from the same
calendar period last year (target_end_date - 364d) as the seasonal base, optionally
ratio-adjusted by the current-to-prior-year level. This should substantially reduce
error on long-lead origins where the last observation is from a completely different
season.

Deviation note: The short-lead branch uses a 14-day search window (matching the parent)
while the long-lead branch uses a 21-day window (as specified in the direction), since
long-lead origins may have sparser data around the target-prior-year date.
"""

import json
import os
import math
import pandas as pd


def find_nearest(dates, values, target, max_days=21):
    """Find the value of the observation nearest to target date within max_days."""
    if len(dates) == 0:
        return None
    idx = dates.get_indexer([target], method="nearest")[0]
    if idx is not None and 0 <= idx < len(dates):
        diff = abs((dates[idx] - target).days)
        if diff <= max_days:
            return values[idx]
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]

    # Compute lag_days
    lag_days = (target_end_date - last_date).days

    # If lag_days is not finite or negative, use fallback
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)

    prediction = None

    if lag_days <= 28:
        # Short-lead branch: ratio-adjusted seasonal naive (same as parent)
        t52 = target_end_date - pd.Timedelta(days=364)
        l52 = last_date - pd.Timedelta(days=364)

        y52 = find_nearest(dates, values, t52, max_days=14)
        ylead = find_nearest(dates, values, l52, max_days=14)

        if y52 is not None and ylead is not None and ylead > 0:
            scale = last_val / ylead
            scale = max(0.5, min(2.0, scale))
            prediction = y52 * scale
        else:
            prediction = last_val
    else:
        # Long-lead branch: same-season reference
        t52 = target_end_date - pd.Timedelta(days=364)
        y52 = find_nearest(dates, values, t52, max_days=21)

        if y52 is not None:
            l52 = last_date - pd.Timedelta(days=364)
            ylead = find_nearest(dates, values, l52, max_days=21)

            if ylead is not None and ylead > 0:
                scale = last_val / ylead
                scale = max(0.5, min(2.0, scale))
                prediction = y52 * scale
            else:
                prediction = y52
        else:
            # Fallback to persistence if no seasonal reference available
            prediction = last_val

    # Clamp to non-negative finite value
    if prediction is None or not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    prediction = float(prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```