

```python
"""
Short-lag latest-pair 364-day ratio for weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap <= 21 days (short-lag branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. Find the nearest observation to target_ly; accept as seasonal base only if
      within 21 days and value > 0.
   c. Scan the last up to 3 observations (newest first); for each, find the
      nearest observation 364 days earlier. If within 21 days and value > 0,
      compute ratio = current / prior and stop.
   d. Prediction = seasonal_base * ratio (or just seasonal_base if no valid ratio).
3. If gap > 21 days (long-lag branch): prediction = last finite observation.

Rationale: The parent's 6-pair ratio average overfits seasonal scale, producing
worse MAE (779.63) than simple persistence (525.77). Using only the newest valid
364-day pair gives a less biased current-season scale, especially when early-season
prior-year denominators are small or from a different epidemic phase.

Fallbacks:
- No finite rows: write 0.
- Fewer than 3 finite rows: write mean of finite values.
- No valid seasonal base: use last finite value.
- No valid ratio: use seasonal base alone.
- Non-finite or negative prediction: clip to 0.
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
        # Long-lag branch: persistence
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Short-lag branch ---
    target_ly = target_end_date - pd.Timedelta(days=364)

    # Find seasonal base: nearest observation to target_ly
    diffs = (df["date"] - target_ly).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days

    base_accepted = False
    seasonal_base = None

    if min_diff_days <= 21:
        candidate_val = float(df["admissions"].iloc[min_diff_idx])
        if candidate_val > 0:
            base_accepted = True
            seasonal_base = candidate_val

    if not base_accepted:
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

        # Find nearest observation to prior_target in the full history
        prior_diffs = (df["date"] - prior_target).abs()
        prior_idx = prior_diffs.idxmin()
        prior_diff_days = prior_diffs.loc[prior_idx].days
        w = float(df["admissions"].iloc[prior_idx])

        if prior_diff_days <= 21 and w > 0:
            ratio = v / w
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