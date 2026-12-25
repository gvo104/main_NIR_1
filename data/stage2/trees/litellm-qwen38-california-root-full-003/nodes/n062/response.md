

```python
"""
Multi-pair ratio for short-lag weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap > 21 days (long-lag branch): Use the 364-day-prior seasonal base
   directly as the prediction (same as parent).
3. If gap <= 21 days (short-lag branch, modified from parent):
   a. Compute target_ly = target_end_date - 364 days.
   b. Find seasonal_base as nearest obs to target_ly within 21 days, value > 0.
   c. Take the last up to 3 finite observations from the history.
   d. For each, compute prior_target = obs_date - 364 days and find the nearest
      observation within 21 days with value > 0.
   e. Collect all valid (recent_value, prior_value) pairs.
   f. If >= 2 valid pairs: ratio = mean(recent_values) / mean(prior_values).
   g. If exactly 1 valid pair: ratio = that single ratio.
   h. If 0 valid pairs: prediction = seasonal_base.
   i. prediction = seasonal_base * ratio. Clip to [0, inf).
4. Fallback: if fewer than 3 finite rows, use mean of available rows.

Rationale: On short-lag origins, individual weekly values are noisy. Averaging
ratios from up to 3 recent observations (paired with their 364-day-prior
counterparts) reduces variance in the ratio estimate compared to using only
the single latest valid pair, expected to reduce MAE by 5-15 points.

Control check trace:
- target_end_date = 2024-11-23, last obs = 2024-11-09, gap = 14 <= 21.
- target_ly = 2024-11-23 - 364 = 2023-11-23. Nearest obs: 2023-11-25 (459), 2 days.
- Last 3 obs: 2024-11-09 (142), 2024-11-02 (89), 2024-10-26 (130).
- Pairs: (142, 231) via 2023-11-11, (89, 231) via 2023-11-11, possibly a third.
- With >= 2 valid pairs: ratio = mean(recent) / mean(prior).
- Prediction = 459 * ratio. With 2 pairs: 459 * (115.5/231) ≈ 229.5.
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

    # --- Short-lag branch (modified: multi-pair ratio) ---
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

    # --- Take last up to 3 finite observations ---
    recent = df.tail(3)

    # --- For each, find the 364-day-prior observation and collect valid pairs ---
    recent_values = []
    prior_values = []

    for i in range(len(recent) - 1, -1, -1):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])

        prior_target = d - pd.Timedelta(days=364)
        prior_val, prior_diff = find_nearest_obs(df, prior_target, max_days=21)

        if prior_val is not None:
            recent_values.append(v)
            prior_values.append(prior_val)

    # --- Compute ratio from collected pairs ---
    if len(recent_values) >= 2:
        mean_recent = sum(recent_values) / len(recent_values)
        mean_prior = sum(prior_values) / len(prior_values)
        if mean_prior == 0:
            # Should not happen since find_nearest_obs requires value > 0,
            # but guard against division by zero
            pred = seasonal_base
        else:
            ratio = mean_recent / mean_prior
            pred = seasonal_base * ratio
    elif len(recent_values) == 1:
        ratio = recent_values[0] / prior_values[0]
        pred = seasonal_base * ratio
    else:
        # 0 valid pairs: use seasonal_base directly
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