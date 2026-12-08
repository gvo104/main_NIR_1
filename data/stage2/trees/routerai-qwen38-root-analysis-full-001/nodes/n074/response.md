```python
"""
Multi-week averaged seasonal ratio for one-week-ahead forecasting of weekly US influenza hospital admissions.

Mechanism:
- Computes S_target: the nearest observation to (target_end_date - 364 days), searched within ±14 then ±28 days.
- For each of the last k=min(6, len(df)) observations (date_i, val_i), finds the nearest observation to (date_i - 364d) within ±14d then ±28d.
- If found and >0, computes ratio_i = val_i / that_value.
- If len(valid_ratios) >= 2: avg_ratio = mean(valid_ratios), clip to [0.5, 2.0], prediction = S_target * avg_ratio.
- If len(valid_ratios) == 1: prediction = S_target * clip(valid_ratios[0], 0.5, 2.0).
- If len(valid_ratios) == 0 or S_target is None/zero: fall back to mean of observations in target month ± 1 month; if empty, overall mean.
- Ensure the final prediction is finite and nonnegative.

Deviation from parent (n036):
- The parent used only the last observation's single point-ratio. This implementation averages the last 6 weekly
  point-ratios to reduce variance in the seasonal intensity estimate. This is expected to improve MAE on short-lag
  origins (28 of 35) where week-to-week ratio noise is largest, while preserving long-lag performance since the
  mechanism is identical for all origins.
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
        # Step 1: Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            # Step 2: Compute ratios for the last k observations
            k = min(6, len(df))
            last_k = df.iloc[-k:].reset_index(drop=True)

            valid_ratios = []
            for i in range(len(last_k)):
                date_i = last_k["date"].iloc[i]
                val_i = float(last_k["admissions"].iloc[i])

                seasonal_date_i = date_i - pd.Timedelta(days=364)
                ref_val = find_nearest_value(df, seasonal_date_i, window_days=14)
                if ref_val is None:
                    ref_val = find_nearest_value(df, seasonal_date_i, window_days=28)

                if ref_val is not None and ref_val > 0:
                    ratio_i = val_i / ref_val
                    valid_ratios.append(ratio_i)

            if len(valid_ratios) >= 2:
                avg_ratio = float(np.mean(valid_ratios))
                avg_ratio = float(np.clip(avg_ratio, 0.5, 2.0))
                prediction = S_target * avg_ratio
            elif len(valid_ratios) == 1:
                ratio = float(np.clip(valid_ratios[0], 0.5, 2.0))
                prediction = S_target * ratio
            else:
                # No valid ratios: fall back to seasonal naive (S_target)
                prediction = S_target
        else:
            # S_target not found or zero: fallback to mean of observations in target month ± 1 month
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