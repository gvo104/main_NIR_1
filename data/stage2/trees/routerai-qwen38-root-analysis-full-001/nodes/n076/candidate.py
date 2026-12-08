"""
Lag-adaptive blend of seasonal ratio and persistence for weekly US influenza hospital admissions.

Mechanism:
- Computes h = (target_end_date - last_obs_date).days / 7.0 (horizon in weeks).
- Computes S_target = nearest observation to (target_end_date - 364 days) within ±14, then ±28.
- Computes S_recent = nearest observation to (last_obs_date - 364 days) within ±14, then ±28.
- If both S_target > 0 and S_recent > 0:
    raw_ratio = last_obs_value / S_recent, clipped to [0.3, 3.0]
    seasonal_pred = S_target * raw_ratio
    alpha determined by h: h<=2 -> 1.0, h<=4 -> 0.75, h<=8 -> 0.5, else 0.3
    prediction = alpha * seasonal_pred + (1 - alpha) * last_obs_value
- Fallbacks: if S_target not found or zero -> persistence (last_obs_value).
             if S_recent not found or zero -> persistence (last_obs_value).
             if len(df) == 0 -> prediction = 0.
- Ensures finite nonnegative output.

Rationale:
The pure seasonal ratio (parent, MAE 6638) is worse than persistence (MAE 6333) and n007 (MAE 6252).
The seasonal ratio introduces net error, especially at long lags where the seasonal reference
is computed from sparse prior-year data. By blending with persistence weighted by lag distance,
we preserve seasonal information when reliable (short lag, alpha close to 1) and defer to
persistence when the seasonal reference is distant and uncertain (long lag, alpha close to 0).

Deviation from direction: None. Implemented exactly as specified.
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

        # Horizon in weeks (calendar-based)
        h = (target_end_date - last_obs_date).days / 7.0

        # Step 1: Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        # Step 2: Compute S_recent (seasonal reference for last observation)
        seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
        S_recent = find_nearest_value(df, seasonal_recent_date, window_days=14)
        if S_recent is None:
            S_recent = find_nearest_value(df, seasonal_recent_date, window_days=28)

        # Step 3: Determine prediction
        if (
            S_target is not None
            and S_target > 0
            and S_recent is not None
            and S_recent > 0
        ):
            raw_ratio = last_obs_value / S_recent
            raw_ratio = float(np.clip(raw_ratio, 0.3, 3.0))
            seasonal_pred = S_target * raw_ratio

            # Determine alpha based on horizon
            if h <= 2:
                alpha = 1.0
            elif h <= 4:
                alpha = 0.75
            elif h <= 8:
                alpha = 0.5
            else:
                alpha = 0.3

            prediction = alpha * seasonal_pred + (1.0 - alpha) * last_obs_value
        else:
            # Fallback: persistence
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
