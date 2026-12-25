

```python
"""
Multi-point median ratio for short-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. For each of the last 3 observations with dates d_i and values v_i, find the row in history closest to d_i - 364 days within ±14 days tolerance; call its value ref_i.
  2. For each i where ref_i is found and ref_i > 0, compute ratio_i = v_i / ref_i.
  3. If >= 2 valid ratios exist, use median(ratios) as the intensity ratio; if exactly 1, use that ratio; if 0, fall back to persistence (forecast = last_value).
  4. Compute seasonal_ref: find row closest to target_end_date - 364 days within ±14 days.
  5. If 0.1 <= ratio <= 3.0 and seasonal_ref is not None: forecast = seasonal_ref * ratio. Else: forecast = last_value.
- For long-lag origins (lag_days > 28): single-year seasonal reference at target_end_date - 364 days, fallback to overall median if not found.
- Clip forecast to [0, inf), ensure finite.

Applicability: During the rising or falling phase of the influenza season, using a single-point ratio can be sensitive to one atypical observation. Taking the median of 3 ratios reduces variance in the intensity estimate compared to a single-point ratio.

Deviation from parent: The parent uses a single-point ratio (last_value / last_year_recent). This implementation computes ratios for the last 3 observations and takes their median, which is more robust to individual weekly noise or atypical values.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the row in df closest to target_date within tolerance_days. Returns the admissions value or None."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = date_diffs[mask].idxmin()
        return float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short lag: multi-point median ratio
        # Step 1-2: Compute ratios for the last 3 observations
        n = min(3, len(df))
        last_three = df.iloc[-n:]

        ratios = []
        for i in range(n):
            d_i = last_three["date"].iloc[i]
            v_i = float(last_three["admissions"].iloc[i])
            ref_target = d_i - pd.Timedelta(days=364)
            ref_i = find_closest(df, ref_target, tolerance_days=14)
            if ref_i is not None and ref_i > 0:
                ratio_i = v_i / ref_i
                ratios.append(ratio_i)

        # Step 3: Determine the intensity ratio
        if len(ratios) >= 2:
            intensity_ratio = float(np.median(ratios))
        elif len(ratios) == 1:
            intensity_ratio = ratios[0]
        else:
            intensity_ratio = None  # fall back to persistence

        # Step 4: Find seasonal_ref (same week last year as target)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_ref = find_closest(df, ref_target, tolerance_days=14)

        # Step 5: Apply ratio scaling or fallback
        if (
            intensity_ratio is not None
            and seasonal_ref is not None
            and 0.1 <= intensity_ratio <= 3.0
        ):
            forecast = seasonal_ref * intensity_ratio
        else:
            forecast = last_value  # persistence fallback
    else:
        # Long lag: single-year seasonal reference (k=1)
        ref = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback: overall median
            forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```