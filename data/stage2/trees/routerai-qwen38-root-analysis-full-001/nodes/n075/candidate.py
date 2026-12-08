"""
Season-peak ratio for long-lag origins with multi-week averaged seasonal ratio for short-lag origins.

Mechanism:
- Computes lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 60 (short-lag):
  - For each of the last up to 6 observations, finds the nearest observation 364 days prior
  - Computes ratio_i = obs_i / prior_obs_i for each valid pair (prior > 0)
  - Averages the valid ratios, clips to [0.5, 2.0]
  - prediction = S_target * avg_ratio
- If lag_days > 60 (long-lag):
  - Determines current flu season start based on last_obs_date month:
    - If month >= 10: season starts Oct 1 of same calendar year
    - If month <= 4: season starts Oct 1 of previous calendar year
  - current_season_mask: dates from season start to last_obs_date (inclusive)
  - prior_season_mask: dates from Oct 1 of (season_start_year - 1) to Apr 30 of season_start_year
  - current_peak = max admissions in current_season_mask
  - prior_peak = max admissions in prior_season_mask
  - If prior_peak > 0 and S_target valid: peak_ratio = clip(current_peak / prior_peak, 0.5, 2.0)
    prediction = S_target * peak_ratio
  - Otherwise: fall back to overall mean of all admissions
- S_target: nearest observation to (target_end_date - 364 days), searched within ±14 then ±28 days
- Ensure finite and nonnegative.

Deviation from parent (n036):
- Added a branch on lag_days. For long-lag origins (lag > 60), the parent's single point-ratio
  (last_obs / its 364d-prior) over-predicts because the last observation is in spring and its
  ratio is inflated relative to the target week in fall. The season-peak ratio compares the peak
  of the current flu season (Oct–Apr) to the peak of the prior flu season, giving a more robust
  intensity signal that is less sensitive to the exact week the last observation falls in.
- For short-lag origins, uses a multi-week averaged ratio (last 6 weeks) instead of a single
  point ratio for additional smoothing and robustness.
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

        # Compute lag_days
        lag_days = (target_end_date - last_obs_date).days

        # Step 1: Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if lag_days <= 60:
            # Short-lag: multi-week averaged seasonal ratio
            if S_target is not None and S_target > 0:
                # Compute ratios for last up to 6 observations
                n_recent = min(6, len(df))
                recent_df = df.iloc[-n_recent:].reset_index(drop=True)

                ratios = []
                for i in range(len(recent_df)):
                    obs_date = recent_df["date"].iloc[i]
                    obs_val = float(recent_df["admissions"].iloc[i])
                    prior_date = obs_date - pd.Timedelta(days=364)
                    prior_val = find_nearest_value(df, prior_date, window_days=14)
                    if prior_val is None:
                        prior_val = find_nearest_value(df, prior_date, window_days=28)
                    if prior_val is not None and prior_val > 0:
                        ratios.append(obs_val / prior_val)

                if len(ratios) > 0:
                    avg_ratio = float(np.mean(ratios))
                    avg_ratio = float(np.clip(avg_ratio, 0.5, 2.0))
                    prediction = S_target * avg_ratio
                else:
                    # No valid ratios found: use S_target directly
                    prediction = S_target
            else:
                # S_target not found or zero: fallback to mean of observations in target month ± 1 month
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 2) % 12) + 1,
                    target_month,
                    (target_month % 12) + 1,
                }
                month_mask = df["date"].dt.month.isin(months_in_range)
                subset = df[month_mask]
                if len(subset) > 0:
                    prediction = float(subset["admissions"].mean())
                else:
                    prediction = float(df["admissions"].mean())

        else:
            # Long-lag: season-peak ratio
            if S_target is not None and S_target > 0:
                # Determine current flu season start
                last_obs_month = last_obs_date.month
                if last_obs_month >= 10:
                    # Oct, Nov, Dec: season started this calendar year
                    season_start_year = last_obs_date.year
                else:
                    # Jan-Apr: season started previous calendar year
                    season_start_year = last_obs_date.year - 1

                current_season_start = pd.Timestamp(
                    year=season_start_year, month=10, day=1
                )
                # current_season_mask: from season start to last_obs_date
                current_mask = (df["date"] >= current_season_start) & (
                    df["date"] <= last_obs_date
                )
                current_subset = df[current_mask]

                # prior_season: Oct 1 of (season_start_year - 1) to Apr 30 of season_start_year
                prior_season_start = pd.Timestamp(
                    year=season_start_year - 1, month=10, day=1
                )
                prior_season_end = pd.Timestamp(year=season_start_year, month=4, day=30)
                prior_mask = (df["date"] >= prior_season_start) & (
                    df["date"] <= prior_season_end
                )
                prior_subset = df[prior_mask]

                if len(current_subset) > 0 and len(prior_subset) > 0:
                    current_peak = float(current_subset["admissions"].max())
                    prior_peak = float(prior_subset["admissions"].max())

                    if prior_peak > 0:
                        peak_ratio = current_peak / prior_peak
                        peak_ratio = float(np.clip(peak_ratio, 0.5, 2.0))
                        prediction = S_target * peak_ratio
                    else:
                        prediction = float(df["admissions"].mean())
                else:
                    # Insufficient data for season peaks: fall back to overall mean
                    prediction = float(df["admissions"].mean())
            else:
                # S_target not found or zero: fall back to overall mean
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
