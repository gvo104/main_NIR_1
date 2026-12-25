

```python
"""
Geometric mean blend of lag-matched ratio and seasonal anchor for short-lag origins,
with same-week-last-year anchor for long-lag origins.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort, and retain rows with
   date <= min(issue_date, target_end_date).
2. Compute lag_days = (target_end_date - max(retained date)).days.
3. If lag_days <= 28 (short-lag branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. Find val_a at date == target_ly (same-week-last-year anchor).
   c. Find val_b at date == (target_ly - lag_days days) (the observation
      lag_days before the same-week-last-year anchor, matching the current
      lag structure).
   d. If both exist and val_b > 0:
      - ratio_pred = last_obs * (val_a / val_b)  [captures local dynamics]
      - seasonal_anchor = val_a                   [captures absolute level]
      - pred = sqrt(ratio_pred * seasonal_anchor) [geometric mean blend]
   e. Fallbacks:
      - If val_a is missing: use persistence (last_obs).
      - If val_a exists but val_b is missing or val_b == 0: use val_a directly.
4. If lag_days > 28 (long-lag branch, unchanged from parent):
   a. Compute target_ly = target_end_date - 364 days.
   b. If exact date match exists, use its admissions.
   c. Otherwise, use median of rows within ±14 days of target_ly.
   d. If that set is empty, use the closest observation to target_ly.
5. Ensure finite nonnegative output.

Applicability: The geometric mean of the ratio prediction and the seasonal
anchor hedges between local trajectory (which may overshoot or undershoot)
and the absolute seasonal level (which may not reflect current season
intensity). This is particularly robust when one signal is an order of
magnitude off.

Deviation from parent: The parent uses pure ratio (last_obs * val_a/val_b)
for short-lag origins. This implementation blends the ratio with the
seasonal anchor via geometric mean, reducing sensitivity to errors in
either individual estimate. The long-lag branch is unchanged.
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

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no rows remain ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Compute lag_days ---
    max_date = df["date"].iloc[-1]
    lag_days = (target_end_date - max_date).days

    last_obs = float(df["admissions"].iloc[-1])

    if lag_days <= 28:
        # --- Short-lag geometric mean blend branch ---
        target_ly = target_end_date - pd.Timedelta(days=364)
        target_ly_lag = target_ly - pd.Timedelta(days=lag_days)

        # Search for exact date matches
        val_a = None  # admissions at target_ly (seasonal anchor)
        val_b = None  # admissions at target_ly - lag_days (ratio denominator)

        mask_a = df["date"] == target_ly
        if mask_a.any():
            val_a = float(df.loc[mask_a, "admissions"].iloc[0])

        mask_b = df["date"] == target_ly_lag
        if mask_b.any():
            val_b = float(df.loc[mask_b, "admissions"].iloc[0])

        if val_a is None:
            # Fallback: persistence
            pred = last_obs
        elif val_b is None or val_b == 0:
            # Use seasonal anchor directly
            pred = val_a
        else:
            # Geometric mean of ratio prediction and seasonal anchor
            ratio_pred = last_obs * (val_a / val_b)
            seasonal_anchor = val_a
            pred = np.sqrt(ratio_pred * seasonal_anchor)
    else:
        # --- Long-lag seasonal anchor branch (unchanged from parent) ---
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Check for exact date match first
        exact_mask = df["date"] == target_ly
        exact_rows = df[exact_mask]

        if len(exact_rows) >= 1:
            pred = float(exact_rows["admissions"].median())
        else:
            # Collect rows within ±14 days of target_ly
            window_start = target_ly - pd.Timedelta(days=14)
            window_end = target_ly + pd.Timedelta(days=14)
            mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            in_window = df[mask]

            if len(in_window) >= 1:
                pred = float(in_window["admissions"].median())
            else:
                # Fallback: single closest observation to target_ly
                diffs = (df["date"] - target_ly).abs()
                idx = diffs.idxmin()
                pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```