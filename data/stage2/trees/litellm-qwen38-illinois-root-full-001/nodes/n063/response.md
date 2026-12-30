

```python
"""
Season-gated YoY ratio for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days. Find nearest row within ±7 days.
  2. Season gate: compute ISO week-of-year for the last observation date and swly_date.
     If the circular week difference ≤ 13, they are in the same seasonal phase.
  3. If swly is None: fallback to 4-week linear trend extrapolation, clamped ≥ 0.
  4. If swly is not None and same_season: compute YoY ratios from last min(4,n) observations.
     For each, find its SWLY counterpart (obs_date - 364, within ±7 days). If found and > 0,
     record ratio = obs/swly_obs. If ≥ 2 valid ratios: forecast = swly * median(ratios),
     capped to [0.3, 3.0]. If < 2: forecast = swly.
  5. If swly is not None and NOT same_season: forecast = swly (raw, no ratio).
  6. Clamp forecast ≥ 0.

Rationale:
  In long-lag regimes (e.g., spring observations predicting a winter target), the YoY ratio
  computed from spring-to-spring comparisons does not transfer to the winter-to-winter
  relationship. Gating by seasonal proximity prevents extreme over-predictions.

Deviation from parent:
  - Adds the seasonal proximity gate (ISO week diff ≤ 13) before applying the ratio.
  - In cross-season cases, falls back to raw SWLY instead of applying a potentially
    misleading ratio.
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


def iso_week(ts):
    """Get ISO week number of a pandas Timestamp."""
    return ts.isocalendar()[1]


def main():
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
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

    # Step 2: Season gate
    last_obs_date = history_dates.iloc[-1]
    woly_last = iso_week(last_obs_date)
    woly_swly = iso_week(swly_target_date)
    diff = abs(woly_last - woly_swly)
    diff = min(diff, 52 - diff)
    same_season = (diff <= 13)

    # Step 3-5: Determine forecast
    if swly_target is None:
        # Fallback: 4-week linear trend extrapolation
        n_recent = min(4, n)
        recent = history.iloc[-n_recent:]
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
    elif same_season:
        # Compute ratios from recent observations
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
        if len(ratios) >= 2:
            scale = float(np.median(ratios))
            scale = max(0.3, min(3.0, scale))
            forecast = swly_target * scale
        else:
            forecast = swly_target
    else:
        # Cross-season: use raw SWLY
        forecast = swly_target

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```