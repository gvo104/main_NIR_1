"""
Season-peak intensity ratio for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference for the target week (target_end_date - 364 days) using
  nearest-observation search (±14 then ±28 days).
- For short-lag origins (h <= 4 weeks): uses the parent's ratio-of-last-obs-to-its-own
  seasonal reference, clamped to [0.5, 2.0], multiplied by S_target.
- For long-lag origins (h > 4 weeks): computes a season-peak intensity ratio.
  The most recent season window is the last 26 weeks (182 days) of data ending at the
  last observation date. The prior season window is the 26 weeks immediately before.
  The ratio of peak admissions in the recent window to peak in the prior window,
  clipped to [0.3, 3.0], is multiplied by S_target. This captures whether the current
  flu season is running stronger or weaker overall, which is informative even when
  the last observation is months away from the target.

Applicability:
- Best for origins where the last observation is more than 4 weeks before the target
  and both the recent and prior season windows have sufficient data.
- For short-lag origins, behaves identically to the parent.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If S_target still not found or is zero, use mean of observations in same month ± 1 month.
3. If that subset is empty, use overall mean.
4. If prior season window has < 4 observations, extend backward by 26-week increments
   until at least 4 are found or data is exhausted.
5. If peak_prior is 0 or not found, fall back to pure S_target.
6. If recent window is empty, fall back to pure S_target.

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
                # Short-lag: parent's ratio adjustment
                seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
                S_recent = find_nearest_value(df, seasonal_recent_date, window_days=14)

                if S_recent is not None and S_recent > 0:
                    ratio = last_obs_value / S_recent
                    ratio = float(np.clip(ratio, 0.5, 2.0))
                    prediction = S_target * ratio
                else:
                    # S_recent not found or zero: use pure seasonal naive
                    prediction = S_target
            else:
                # Long-lag: season-peak intensity ratio
                # (1) Most recent season window: last 26 weeks ending at last_obs_date
                recent_start = last_obs_date - pd.Timedelta(days=182)
                recent_mask = (df["date"] > recent_start) & (
                    df["date"] <= last_obs_date
                )
                recent_window = df[recent_mask]

                # (2) Prior season window: 26 weeks immediately before the most recent
                prior_end = last_obs_date - pd.Timedelta(days=182)
                prior_start = last_obs_date - pd.Timedelta(days=364)
                prior_mask = (df["date"] > prior_start) & (df["date"] <= prior_end)
                prior_window = df[prior_mask]

                # If prior window has fewer than 4 observations, extend backward
                if len(prior_window) < 4:
                    extended_start = prior_start
                    while len(prior_window) < 4:
                        extended_start = extended_start - pd.Timedelta(days=182)
                        prior_mask = (df["date"] > extended_start) & (
                            df["date"] <= prior_end
                        )
                        prior_window = df[prior_mask]
                        if extended_start <= df["date"].iloc[0]:
                            break

                # Compute peaks
                if len(recent_window) > 0:
                    peak_recent = float(recent_window["admissions"].max())
                else:
                    peak_recent = 0.0

                if len(prior_window) > 0:
                    peak_prior = float(prior_window["admissions"].max())
                else:
                    peak_prior = 0.0

                # (3) Compute season ratio
                if peak_prior > 0 and peak_recent > 0:
                    season_ratio = peak_recent / peak_prior
                    season_ratio = float(np.clip(season_ratio, 0.3, 3.0))
                    prediction = S_target * season_ratio
                else:
                    # Fallback: pure S_target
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
