

```python
"""
Seasonal Ratio (YoY Scale Factor) for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_target_date = target_end_date - 364 days. Find the row in history
     closest to swly_target_date within ±7 days. If found, swly_target = its admissions.
  2. For each of the last min(4, n) observations, compute its swly_date = obs_date - 364 days.
     Find the closest row in history within ±7 days. If found and that row's admissions > 0,
     record ratio = obs_admissions / swly_admissions.
  3. If swly_target is not None and at least 2 valid ratios exist:
     scale = median(ratios); forecast = swly_target * scale.
  4. If swly_target is not None but fewer than 2 valid ratios:
     forecast = swly_target.
  5. If swly_target is None: fall back to 4-week linear trend extrapolation
     (fit y=a+bx on last min(4,n) points, extrapolate to target_end_date, clamp ≥0).
  6. Clamp final forecast to ≥ 0.

Applicability:
  - In short-lag regimes (recent observations available), the YoY ratio captures
    year-over-year intensity shifts directly. If the current season is running at
    63% of last year's pace, the target week should also be at ~63% of its SWLY.
  - In long-lag regimes (spring-to-winter gap), recent observations are in a different
    season, so their SWLY counterparts may not exist or may be in the same season
    (spring-to-spring), giving a stable ratio.
  - When fewer than 2 valid ratios exist (e.g., history too short for SWLY lookups),
    falls back to raw SWLY value.

Deviation from parent:
  - Replaces the additive 50/50 blend (0.5*SWLY + 0.5*trend) with a multiplicative
    seasonal ratio approach. The ratio method directly encodes the proportional
    relationship between current and prior year intensity, which is more natural
    for seasonal phenomena like influenza.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, target_date, tolerance_days=7):
    """Find the index in history_dates closest to target_date within tolerance."""
    diffs = (history_dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs.loc[idx] <= pd.Timedelta(days=tolerance_days):
        return idx
    return None


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    history_dates = history["date"]

    # Step 1: Find SWLY target value
    swly_target_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest(history_dates, swly_target_date)

    if swly_idx is not None:
        swly_target = float(history["admissions"].iloc[swly_idx])
    else:
        swly_target = None

    # Step 2: Compute ratios from recent observations
    n_recent = min(4, n)
    recent = history.iloc[-n_recent:]
    ratios = []

    for i in range(n_recent):
        obs_date = recent["date"].iloc[i]
        obs_admissions = float(recent["admissions"].iloc[i])
        obs_swly_date = obs_date - pd.Timedelta(days=364)
        obs_swly_idx = find_closest(history_dates, obs_swly_date)

        if obs_swly_idx is not None:
            swly_admissions = float(history["admissions"].iloc[obs_swly_idx])
            if swly_admissions > 0:
                ratios.append(obs_admissions / swly_admissions)

    # Step 3-5: Determine forecast
    if swly_target is not None:
        if len(ratios) >= 2:
            scale = float(np.median(ratios))
            forecast = swly_target * scale
        else:
            forecast = swly_target
    else:
        # Fallback: 4-week linear trend extrapolation
        if n < 3:
            forecast = float(history["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_recent, dtype=float)

            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx == 0:
                b = 0.0
                a = y_mean
            else:
                b = Sxy / Sxx
                a = y_mean - b * x_mean

            weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
            forecast = a + b * (n_recent - 1 + weeks_ahead)

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```