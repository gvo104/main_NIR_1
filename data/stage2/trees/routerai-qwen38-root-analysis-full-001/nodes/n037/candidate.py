"""
Multi-week mean seasonal ratio for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference S_target for the target week (target_end_date - 364 days)
  using nearest-observation search (±14 then ±28 days).
- For short-lag origins (h <= 4 weeks): uses the single-observation ratio
  (last_obs / its own S_recent), clipped to [0.5, 2.0], multiplied by S_target.
- For long-lag origins (h > 4 weeks): takes the last K = min(6, len(df)) rows.
  For each row, finds its seasonal reference S_i via nearest-observation search at
  date_i - 364 days (±14 then ±28). Computes ratio_i = admissions_i / S_i.
  If at least 2 valid ratios exist, computes mean_ratio = mean(ratios), clipped to
  [0.5, 2.0], and prediction = S_target * mean_ratio.
  If fewer than 2 valid ratios, falls back to single last-obs ratio.

Rationale:
A single observation's ratio is noisy, especially during the steep decline phase where
week-to-week values change rapidly. Averaging the ratio over the last 6 observations
smooths this noise and produces a more stable season-intensity estimate, reducing
variance in long-lag predictions where the last observation is already 23+ weeks
before the target.

Applicability:
- Best for origins where the last observation is more than 4 weeks before the target.
- For short-lag origins, behaves as a simple seasonal ratio adjustment.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If S_target still not found or is zero, use mean of observations in same month ± 1 month.
3. If that subset is empty, use overall mean.
4. If fewer than 2 valid ratios in the long-lag branch, fall back to single last-obs ratio.
5. Ensure finite nonnegative output.

Deviation from direction: None. Implemented as specified.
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

        # Try wider window if not found
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: single-observation ratio
                seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
                S_recent = find_nearest_value(df, seasonal_recent_date, window_days=14)
                if S_recent is None:
                    S_recent = find_nearest_value(
                        df, seasonal_recent_date, window_days=28
                    )

                if S_recent is not None and S_recent > 0:
                    ratio = last_obs_value / S_recent
                    ratio = float(np.clip(ratio, 0.5, 2.0))
                    prediction = S_target * ratio
                else:
                    # S_recent not found or zero: use pure seasonal naive
                    prediction = S_target
            else:
                # Long-lag: multi-week mean seasonal ratio
                K = min(6, len(df))
                last_K = df.iloc[-K:]

                ratios = []
                for i in range(len(last_K)):
                    date_i = last_K["date"].iloc[i]
                    value_i = float(last_K["admissions"].iloc[i])

                    seasonal_ref_date = date_i - pd.Timedelta(days=364)
                    S_i = find_nearest_value(df, seasonal_ref_date, window_days=14)
                    if S_i is None:
                        S_i = find_nearest_value(df, seasonal_ref_date, window_days=28)

                    if S_i is not None and S_i > 0:
                        ratio_i = value_i / S_i
                        ratios.append(ratio_i)

                if len(ratios) >= 2:
                    mean_ratio = float(np.mean(ratios))
                    mean_ratio = float(np.clip(mean_ratio, 0.5, 2.0))
                    prediction = S_target * mean_ratio
                else:
                    # Fall back to single last-obs ratio
                    seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
                    S_recent = find_nearest_value(
                        df, seasonal_recent_date, window_days=14
                    )
                    if S_recent is None:
                        S_recent = find_nearest_value(
                            df, seasonal_recent_date, window_days=28
                        )

                    if S_recent is not None and S_recent > 0:
                        ratio = last_obs_value / S_recent
                        ratio = float(np.clip(ratio, 0.5, 2.0))
                        prediction = S_target * ratio
                    else:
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
