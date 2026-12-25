

```python
"""
Smoothed seasonal window for long-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-lag branch (gap <= 21 days): ratio-adjusted seasonal naive.
  Compute ratio = V / V_ly where V is the last observation and V_ly is the
  nearest observation to (last_date - 364 days). Multiply this ratio by
  T_ly_val (nearest observation to target_end_date - 364 days).
- Long-lag branch (gap > 21 days): Instead of using a single nearest
  observation to target_end_date - 364 days, we average ALL observations
  within +/-14 days of that date. If none exist within 14 days, expand to
  +/-21 days. If still none, try target_end_date - 728 days with the same
  expanding window logic. If still none, fall back to the last finite value.

Rationale: A single observation at the same week last year can be an outlier
(e.g., a spike week). Averaging nearby observations gives a more stable
estimate of the typical seasonal level, reducing MAE on long-lag origins.

Fallbacks:
- No finite rows -> 0
- Fewer than 3 finite rows -> mean of finite rows
- Non-finite result -> 0
- Clip to >= 0

Deviation: None from the stated plan.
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


def find_nearest_value(df, target_date, tolerance_days=21):
    """Find the value in df whose date is closest to target_date within tolerance.
    Returns the value as float, or None if not found within tolerance."""
    diffs = (df["date"] - target_date).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days
    if min_diff_days <= tolerance_days:
        val = df["admissions"].iloc[min_diff_idx]
        if np.isfinite(val):
            return float(val)
    return None


def find_window_mean(df, target_date, window_days=14):
    """Find the mean of all observations within +/-window_days of target_date.
    Returns the mean as float, or None if no observations exist in the window."""
    mask = (df["date"] - target_date).abs() <= pd.Timedelta(days=window_days)
    if mask.any():
        vals = df.loc[mask, "admissions"]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            return float(vals.mean())
    return None


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[df["admissions"].notna()].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap <= 21:
        # Short-lag branch: ratio-adjusted seasonal naive
        V = float(df["admissions"].iloc[-1])
        D = last_date

        # Find V_ly: observation closest to D - 364 days (within 21 days)
        target_vly = D - pd.Timedelta(days=364)
        V_ly = find_nearest_value(df, target_vly, tolerance_days=21)

        # Find T_ly_val: observation closest to target_end_date - 364 days (within 21 days)
        target_tly = target_end_date - pd.Timedelta(days=364)
        T_ly_val = find_nearest_value(df, target_tly, tolerance_days=21)

        if V_ly is not None and V_ly > 0 and T_ly_val is not None:
            pred = T_ly_val * (V / V_ly)
        else:
            # Persistence fallback
            pred = V
    else:
        # Long-lag branch: smoothed seasonal window
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Step 1: Try +/-14 days around target_ly
        pred = find_window_mean(df, target_ly, window_days=14)

        # Step 2: If none, expand to +/-21 days
        if pred is None:
            pred = find_window_mean(df, target_ly, window_days=21)

        # Step 3: If still none, try two years prior (target_ly - 364)
        if pred is None:
            target_ly2 = target_ly - pd.Timedelta(days=364)
            pred = find_window_mean(df, target_ly2, window_days=14)

        # Step 4: If still none, expand to +/-21 days around two years prior
        if pred is None:
            pred = find_window_mean(df, target_ly2, window_days=21)

        # Step 5: If still none, fall back to last finite value
        if pred is None:
            pred = float(df["admissions"].iloc[-1])

    # --- Final checks: ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```