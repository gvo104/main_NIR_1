

```python
#!/usr/bin/env python3
"""
Intensity-corrected seasonal analogue for long lags in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21 (short lag): ratio-based seasonal adjustment (same as parent).
- If 21 < gap_days <= 60 (medium lag): 50/50 blend of mean of last 3 and seasonal analogue.
- If 60 < gap_days <= 100: 80/20 blend favoring seasonal analogue over mean of last 3.
- If gap_days > 100 (long lag):
  - Find seasonal_analogue (sa): row closest to (target_end_date - 364d) within 21 days.
  - Compute recent_mean: mean of last min(3, len(df)) admissions.
  - Find last_year_recent (lyr): row closest to (last_date - 364d) within 21 days.
  - If sa is None: forecast = recent_mean.
  - If lyr is None or lyr <= 0: forecast = sa.
  - Else: intensity = recent_mean / lyr, clipped to [0.7, 1.5]. forecast = sa * intensity.

Rationale: For gaps exceeding 100 days, recent observations come from a completely different
season (e.g., spring peak vs. fall target). The parent's level-blend (90/10) mixes incompatible
scales (e.g., November-level 123 mixed with spring-peak-level 249). The intensity ratio
(this_year_recent / last_year_at_same_position) is scale-free and directly estimates relative
epidemic strength, which is the only information recent observations carry for a target 5+ months
away. This keeps the forecast at the seasonal scale while still using recent observations to
estimate whether this year's epidemic is stronger or weaker than last year's.
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest(df, target_date, max_days=21):
    """Find the row in df closest to target_date within max_days. Ties → earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None
    candidates = df[diffs <= pd.Timedelta(days=max_days)]
    cand_diffs = (candidates["date"] - target_date).abs()
    min_cand_diff = cand_diffs.min()
    tied = candidates[cand_diffs == min_cand_diff]
    earliest_idx = tied["date"].idxmin()
    return float(df.loc[earliest_idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Find seasonal analogue target (closest to target_end_date - 364d within 21d)
    analogue_date = target_end_date - pd.Timedelta(days=364)
    diffs = (df["date"] - analogue_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]

    if min_diff <= pd.Timedelta(days=21):
        seasonal_analogue_target = float(df["admissions"].iloc[idx])
    else:
        seasonal_analogue_target = None

    # Branch based on gap_days
    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        target_value = find_closest(df, target_analogue_date, max_days=21)

        if target_value is None:
            forecast = last_obs
        else:
            base_analogue_date = last_date - pd.Timedelta(days=364)
            base_value = find_closest(df, base_analogue_date, max_days=21)

            if base_value is None or base_value <= 0:
                forecast = 0.5 * last_obs + 0.5 * target_value
            else:
                ratio = target_value / base_value
                bounded = float(np.clip(ratio, 0.5, 3.0))
                forecast = 0.5 * (last_obs * bounded) + 0.5 * target_value
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    elif gap_days <= 100:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.8 * seasonal_analogue_target + 0.2 * recent_mean
        else:
            forecast = recent_mean
    else:
        # Long lag (>100 days): intensity-corrected seasonal analogue
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())

        if seasonal_analogue_target is None:
            forecast = recent_mean
        else:
            sa = seasonal_analogue_target
            # Find last year's value at the same position as our recent observations
            last_year_recent_date = last_date - pd.Timedelta(days=364)
            lyr = find_closest(df, last_year_recent_date, max_days=21)

            if lyr is None or lyr <= 0:
                forecast = sa
            else:
                intensity = recent_mean / lyr
                intensity = float(np.clip(intensity, 0.7, 1.5))
                forecast = sa * intensity

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```