

```python
"""
Long-lag 364-day seasonal base for weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap <= 21 days (short-lag branch): identical to parent — find seasonal base
   at target_end_date - 364, scan last 3 observations for a 364-day ratio, and
   predict seasonal_base * ratio (or seasonal_base if no valid ratio).
3. If gap > 21 days (long-lag branch, the key modification):
   a. Compute target_ly = target_end_date - 364 days.
   b. Find the nearest observation to target_ly in the full history; accept as
      seasonal base only if within 21 days and value > 0.
   c. If a valid seasonal base is found, use it directly as the prediction.
      (No ratio is applied because in the long-lag case the recent observations
      are from a different season, making a ratio based on them misleading.)
   d. Fallback: if no valid seasonal base, use the last finite observation.
4. Clip to [0, inf) and ensure finite.

Rationale: In long-lag origins (gap 161-203 days), the last observation is from
a different season (e.g., April end-of-season for a November target). The parent's
persistence strategy uses a stale value (e.g., 151 from April) when the true target
is in peak season (e.g., 360 from the same week last year). Using the 364-day-prior
observation directly captures the seasonal level and is expected to reduce MAE
on the 7 long-lag origins by an estimated 100-250 each.

Control check trace:
- target_end_date = 2024-11-16, last obs = 2024-04-27 (value 151), gap = 203 > 21.
- target_ly = 2024-11-16 - 364 = 2023-11-18. Nearest obs: 2023-11-18, value 360.
- Within 21 days (0 days), value > 0. Prediction = 360. Matches expected.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def find_nearest_obs(df, target_date, max_days=21):
    """Find the nearest observation to target_date. Returns (value, days_diff) or (None, None)."""
    diffs = (df["date"] - target_date).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days
    if min_diff_days <= max_days:
        val = float(df["admissions"].iloc[min_diff_idx])
        if val > 0:
            return val, min_diff_days
    return None, None


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)
    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap > 21:
        # --- Long-lag branch: 364-day seasonal base ---
        target_ly = target_end_date - pd.Timedelta(days=364)
        seasonal_base, _ = find_nearest_obs(df, target_ly, max_days=21)

        if seasonal_base is not None:
            pred = seasonal_base
        else:
            # Fallback: last finite observation
            pred = float(df["admissions"].iloc[-1])

        pred = max(0.0, float(pred))
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Short-lag branch (same as parent) ---
    target_ly = target_end_date - pd.Timedelta(days=364)
    seasonal_base, _ = find_nearest_obs(df, target_ly, max_days=21)

    if seasonal_base is None:
        # No valid base: use last finite value
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Scan last up to 3 finite rows from newest to oldest for a valid ratio ---
    ratio = None
    recent = df.tail(3)

    for i in range(len(recent) - 1, -1, -1):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])

        prior_target = d - pd.Timedelta(days=364)
        prior_val, prior_diff = find_nearest_obs(df, prior_target, max_days=21)

        if prior_val is not None:
            ratio = v / prior_val
            break

    # --- Compute prediction ---
    if ratio is not None:
        pred = seasonal_base * ratio
    else:
        pred = seasonal_base

    # --- Final safety: clip and ensure finite ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```