```python
"""
Single last-observation seasonal ratio with widened clip for forecasting weekly US influenza hospital admissions.

Mechanism:
- Computes S_target via nearest-observation search at (target_end_date - 364 days), with ±14 then ±28 day windows.
- Computes S_recent via nearest-observation search at (last_obs_date - 364 days), with ±14 then ±28 day windows.
- If both S_target > 0 and S_recent > 0: ratio = last_obs_value / S_recent, clipped to [0.3, 3.0]. prediction = S_target * ratio.
- This applies uniformly regardless of lag length (no branching on h).

Rationale:
The parent's 6-week mean ratio for long-lag origins averages ratios computed at different seasonal positions, where early-season observations have small denominators that inflate individual ratios. Using only the last observation's ratio (which is at the most similar seasonal position to the target given the ~29-week gap) with a wider clip [0.3, 3.0] preserves the true season-intensity signal without dilution.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If S_target still not found or is zero, use mean of observations in target month ± 1 month, else overall mean.
3. If S_recent not found or zero, use S_target directly (pure seasonal naive).
4. If len(df) == 0, prediction = 0.
5. Ensure finite nonnegative output.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Last observation
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        # Step 1: Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            # Step 2: Compute S_recent (seasonal reference for last observation)
            seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
            S_recent = find_nearest_value(df, seasonal_recent_date, window_days=14)
            if S_recent is None:
                S_recent = find_nearest_value(df, seasonal_recent_date, window_days=28)

            if S_recent is not None and S_recent > 0:
                # Main mechanism: single last-obs ratio with widened clip
                ratio = last_obs_value / S_recent
                ratio = float(np.clip(ratio, 0.3, 3.0))
                prediction = S_target * ratio
            else:
                # S_recent not found or zero: pure seasonal naive
                prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,  # month - 1
                target_month,
                (target_month % 12) + 1,  # month + 1
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```