"""
Pure scaled analogue with season-peak scaling for long-lag origins.

Mechanism:
1. Read history.csv and task.json. Compute lookup_date = target_end_date - 364 days.
2. Find A at lookup_date using exact match, then ±14-day nearest, then median fallback.
3. Compute lag_days = (target_end_date - last_obs_date).days.
4. If lag_days <= 56 (short-lag):
   a. d1_ly = last_obs_date - 364 days.
   b. Find E at d1_ly with ±14-day window.
   c. If E > 0: forecast = A * clamp(last_obs_val / E, 0.2, 5.0).
   d. Else: forecast = A.
5. If lag_days > 56 (long-lag):
   a. Define current_season_window = last 30 weeks ending at last_obs_date.
   b. current_peak = max(admissions) in that window.
   c. Define ly_season_window = same 30-week window shifted back 364 days.
   d. ly_peak = max(admissions) in ly_season_window (use ±14-day nearest for each date, skip missing).
   e. If ly_peak > 0: forecast = A * clamp(current_peak / ly_peak, 0.2, 5.0).
   f. Else: forecast = A.
6. Clamp forecast to max(0, forecast).
7. Fallback: if df is empty, forecast = 0. If A not found, A = median of all admissions.
   If current_peak or ly_peak cannot be computed, use unscaled A.

Rationale: The parent's persistence blend (weighting last observation at 75% for
14-day lag) under-predicted during rising phases. The pure scaled analogue (n005,
MAE 369.16) outperformed the parent blend (MAE 402.48). For long-lag origins
(7 of 35), the parent's proximity check always fails so it outputs raw A with no
scaling; the season-peak-ratio scaler captures year-to-year intensity differences.
"""

import json
import os
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns (value, found) where found is True if a match was found
    within window_days of target_date.
    """
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"]), True

    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - target_date).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"]), True

    return None, False


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty df
    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        lag_days = (target_end_date - last_obs_date).days

        # Step 1: Compute lookup date (52 weeks before target)
        lookup_date = target_end_date - pd.Timedelta(days=364)

        # Step 2: Find annual analogue A
        A, found_A = find_value_at_date(df, lookup_date, window_days=14)
        if not found_A:
            A = float(df["admissions"].median())

        # Step 4 or 5: Branch on lag
        if lag_days <= 56:
            # Short-lag: pure scaled analogue (no persistence blend)
            d1_ly = last_obs_date - pd.Timedelta(days=364)
            E, found_E = find_value_at_date(df, d1_ly, window_days=14)

            if found_E and E > 0:
                ratio = last_obs_val / E
                ratio = max(0.2, min(5.0, ratio))
                forecast = A * ratio
            else:
                forecast = A
        else:
            # Long-lag: season-peak-ratio scaler
            # Current season window: last 30 weeks ending at last_obs_date
            window_start = last_obs_date - pd.Timedelta(weeks=30)
            current_window = df[
                (df["date"] >= window_start) & (df["date"] <= last_obs_date)
            ]

            if len(current_window) > 0:
                current_peak = float(current_window["admissions"].max())
            else:
                current_peak = None

            # LY season window: for each date in current window, find value at date - 364
            ly_values = []
            if len(current_window) > 0:
                for _, row in current_window.iterrows():
                    ly_date = row["date"] - pd.Timedelta(days=364)
                    val, found = find_value_at_date(df, ly_date, window_days=14)
                    if found:
                        ly_values.append(val)

            if ly_values:
                ly_peak = max(ly_values)
            else:
                ly_peak = None

            if current_peak is not None and ly_peak is not None and ly_peak > 0:
                ratio = current_peak / ly_peak
                ratio = max(0.2, min(5.0, ratio))
                forecast = A * ratio
            else:
                forecast = A

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
