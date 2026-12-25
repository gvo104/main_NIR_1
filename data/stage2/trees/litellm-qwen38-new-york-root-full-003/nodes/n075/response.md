

```python
#!/usr/bin/env python3
"""
Ratio-based seasonal scaling for short lag in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21 (short lag):
  1. Find seasonal_analogue = admissions at row closest to (target_end_date - 364d) within 21 days, ties to earlier date.
     If None, forecast = last_obs and stop.
  2. Find earlier_seasonal = admissions at row closest to (target_end_date - 378d) within 21 days.
     If found: adjusted_seasonal = max(0, seasonal_analogue + 0.5*(seasonal_analogue - earlier_seasonal));
     else: adjusted_seasonal = seasonal_analogue.
  3. If seasonal_analogue > 0: ratio = last_obs / seasonal_analogue; clamp ratio to [0.1, 2.0].
     Else: ratio = 1.0.
  4. forecast = ratio * adjusted_seasonal.
  5. Clip to >= 0.
- If 21 < gap_days <= 60: parent logic (blend recent mean with seasonal analogue).
- If 60 < gap_days <= 120: parent logic (0.7 seasonal + 0.3 recent mean).
- If gap_days > 120: off-season reset (parent logic).

Rationale: The ratio of the current observation to last year's seasonal analogue captures the
relative intensity of this year's epidemic. Multiplying the projected seasonal by this ratio
preserves the proportional relationship rather than averaging absolute levels from different
scales, which is more robust when epidemic intensity varies substantially year to year.

Control check: gap=14, last_obs=55, seasonal_analogue=178 (2023-11-25), earlier_seasonal=88 (2023-11-11),
adjusted_seasonal=178+0.5*(178-88)=223, ratio=55/178≈0.309, forecast≈0.309*223≈68.9.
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

    if gap_days <= 21:
        # Short lag: ratio-based seasonal scaling
        if len(df) < 2:
            forecast = last_obs
        else:
            # Step 1: Find seasonal analogue
            seasonal_analogue_date = target_end_date - pd.Timedelta(days=364)
            seasonal_analogue = find_closest_within(
                df, seasonal_analogue_date, max_days=21
            )

            if seasonal_analogue is None:
                forecast = last_obs
            else:
                seasonal_analogue = float(seasonal_analogue)

                # Step 2: Find earlier seasonal and compute adjusted_seasonal
                earlier_seasonal_date = target_end_date - pd.Timedelta(days=378)
                earlier_seasonal = find_closest_within(
                    df, earlier_seasonal_date, max_days=21
                )

                if earlier_seasonal is not None:
                    earlier_seasonal = float(earlier_seasonal)
                    seasonal_slope = seasonal_analogue - earlier_seasonal
                    adjusted_seasonal = max(
                        0.0, seasonal_analogue + 0.5 * seasonal_slope
                    )
                else:
                    adjusted_seasonal = seasonal_analogue

                # Step 3: Compute ratio
                if seasonal_analogue > 0:
                    ratio = last_obs / seasonal_analogue
                    ratio = max(0.1, min(2.0, ratio))
                else:
                    ratio = 1.0

                # Step 4: forecast
                forecast = ratio * adjusted_seasonal

                # Step 5: Clip to nonnegative
                forecast = max(0.0, forecast)
    elif gap_days <= 60:
        # Medium lag: parent logic
        analogue_date = target_end_date - pd.Timedelta(days=364)
        seasonal_analogue_target = find_closest_within(df, analogue_date, max_days=21)

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * float(seasonal_analogue_target)
        else:
            forecast = recent_mean
    elif gap_days <= 120:
        # Long lag (61-120): parent logic
        analogue_date = target_end_date - pd.Timedelta(days=364)
        seasonal_analogue_target = find_closest_within(df, analogue_date, max_days=21)

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.7 * float(seasonal_analogue_target) + 0.3 * recent_mean
        else:
            # Fallback: closest overall row
            fallback_value = find_closest_overall(df, analogue_date)
            forecast = float(fallback_value)
    else:
        # gap_days > 120: off-season reset (parent logic)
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