

```python
"""
Median multi-ratio seasonal naive for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- When the gap between the last observation and target_end_date is <= 21 days
  (short-lag branch), we compute the median of up to 4 recent ratios. Each ratio
  is V_i / V_ly_i where V_i is one of the last 4 observations and V_ly_i is the
  observation closest to V_i's date minus 364 days (within 21-day tolerance).
  This median ratio serves as the intensity factor, reducing variance from a
  single anomalous week.
- The prediction is T_ly_val * median_ratio, where T_ly_val is the observation
  closest to target_end_date - 364 days (within 21-day tolerance).
- When the gap exceeds 21 days (long-lag branch), we use the parent's logic:
  nearest observation to target_end_date - 364 days; if none within 21 days,
  try target_end_date - 728 days; else last finite value.

Fallbacks:
- No finite rows -> 0
- Fewer than 3 finite rows -> mean of finite rows
- In short-lag: if 0 valid ratios or T_ly_val not found -> persistence (last value)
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
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days
    if min_diff_days <= tolerance_days:
        val = df["admissions"].iloc[min_diff_idx]
        if np.isfinite(val):
            return float(val)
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
        # Short-lag branch: median multi-ratio seasonal naive
        V = float(df["admissions"].iloc[-1])

        # Iterate over last 4 observations (from most recent backward)
        ratios = []
        n_lookback = min(4, n)
        for i in range(n - 1, n - 1 - n_lookback, -1):
            D_i = df["date"].iloc[i]
            V_i = float(df["admissions"].iloc[i])
            target_vly = D_i - pd.Timedelta(days=364)
            V_ly_i = find_nearest_value(df, target_vly, tolerance_days=21)
            if V_ly_i is not None and V_ly_i > 0:
                ratio_i = V_i / V_ly_i
                if np.isfinite(ratio_i):
                    ratios.append(ratio_i)

        # Find T_ly_val: observation closest to target_end_date - 364 days
        target_tly = target_end_date - pd.Timedelta(days=364)
        T_ly_val = find_nearest_value(df, target_tly, tolerance_days=21)

        if len(ratios) >= 1 and T_ly_val is not None:
            median_ratio = float(np.median(ratios))
            pred = T_ly_val * median_ratio
        else:
            # Persistence fallback
            pred = V
    else:
        # Long-lag branch: parent's logic
        target_ly = target_end_date - pd.Timedelta(days=364)

        diffs = (df["date"] - target_ly).abs()
        min_diff_idx = diffs.idxmin()
        min_diff_days = diffs.loc[min_diff_idx].days

        if min_diff_days <= 21:
            candidate = float(df["admissions"].iloc[min_diff_idx])
            if np.isfinite(candidate):
                pred = candidate
            else:
                pred = float(df["admissions"].iloc[-1])
        else:
            # Try target_ly - 364 days (two years before target)
            target_ly2 = target_ly - pd.Timedelta(days=364)
            diffs2 = (df["date"] - target_ly2).abs()
            mask = diffs2 <= pd.Timedelta(days=21)
            if mask.any():
                pred = float(df.loc[mask, "admissions"].mean())
            else:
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