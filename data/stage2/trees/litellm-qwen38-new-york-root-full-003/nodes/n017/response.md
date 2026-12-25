

```python
#!/usr/bin/env python3
"""
Off-season reset for long lags in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 120: retain parent logic unchanged (short/medium/long branches).
- If gap_days > 120: the latest observations are from a completed seasonal episode.
  Instead of blending with the recent mean (which overstates mid-winter targets),
  anchor the forecast to the prior-year value at the same week as the target.

  For gap_days > 120:
  - target_value: admissions at the row closest to (target_end_date - 364d) within 21 days,
    ties broken by earlier date.
  - base_value: admissions at the row closest to (last_date - 364d) within 21 days,
    ties broken by earlier date.
  - If both found: forecast = 0.85 * target_value + 0.15 * base_value
  - If only target_value: forecast = 0.95 * target_value + 0.05 * last_obs
  - If target_value not found: fallback to closest overall row to (target_end_date - 364d),
    else mean of last up to 3 admissions.

Rationale: When the gap exceeds 120 days, the recent observations are from a completed
seasonal episode (e.g., spring peak) and the target is in a different season (e.g., winter).
The seasonal reset between end-of-season and the target week means the recent level is
poorly predictive. Anchoring to the prior-year target-week value captures the seasonal
pattern while the base_value provides a small adjustment for year-over-year changes.

Control check: gap=203 > 120 triggers off-season reset.
  target_value = 123 (2023-11-18), base_value = 37 (2023-04-29)
  prediction = 0.85*123 + 0.15*37 = 110.1
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_within(df, target_date, max_days=21):
    """Find the row closest to target_date within max_days. Ties broken by earlier date.
    Returns the admissions value or None if no row is within range."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    min_diff = diffs[mask].min()
    candidates = df[mask & (diffs == min_diff)]
    return candidates.sort_values("date").iloc[0]["admissions"]


def find_closest_overall(df, target_date):
    """Find the row closest to target_date without distance constraint. Ties broken by earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    candidates = df[diffs == min_diff]
    return candidates.sort_values("date").iloc[0]["admissions"]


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

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    target_value = None  # For NaN safety fallback

    if gap_days <= 120:
        # Parent logic unchanged
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue_target = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue_target = None

        if gap_days <= 21:
            if seasonal_analogue_target is not None:
                forecast = 0.5 * last_obs + 0.5 * seasonal_analogue_target
            else:
                forecast = last_obs
        elif gap_days <= 60:
            n = min(3, len(df))
            recent_mean = float(df["admissions"].iloc[-n:].mean())
            if seasonal_analogue_target is not None:
                forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
            else:
                forecast = recent_mean
        else:
            # 61-120: parent's long branch
            n = min(3, len(df))
            recent_mean = float(df["admissions"].iloc[-n:].mean())
            if seasonal_analogue_target is not None:
                forecast = 0.7 * seasonal_analogue_target + 0.3 * recent_mean
            else:
                forecast = float(df["admissions"].iloc[idx])
    else:
        # gap_days > 120: off-season reset
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        base_analogue_date = last_date - pd.Timedelta(days=364)

        target_value = find_closest_within(df, target_analogue_date, max_days=21)
        base_value = find_closest_within(df, base_analogue_date, max_days=21)

        if target_value is not None:
            if base_value is not None:
                forecast = 0.85 * float(target_value) + 0.15 * float(base_value)
            else:
                forecast = 0.95 * float(target_value) + 0.05 * last_obs
        else:
            # Fallback: closest overall row to target_end_date - 364d
            fallback_value = find_closest_overall(df, target_analogue_date)
            if fallback_value is not None:
                forecast = float(fallback_value)
            else:
                n = min(3, len(df))
                forecast = float(df["admissions"].iloc[-n:].mean())

    # Ensure finite: if NaN, use target_value if available, else 0
    if not np.isfinite(forecast):
        if target_value is not None and np.isfinite(float(target_value)):
            forecast = float(target_value)
        else:
            forecast = 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```