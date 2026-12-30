"""
Smoothed Year-over-Year Ratio for Short-Lag Forecasting of Weekly Texas Influenza Hospital Admissions.

Mechanism:
  1. Read task.json for target_end_date; read history.csv, sort by date.
  2. Compute target_lag_days = (target_end_date - last_observed_date).days.
  3. Compute target_last_year = target_end_date - 364 days; find seasonal_target via ±7-day lookup.
  4. If target_lag_days <= 42 (short-lag branch):
     - For each of the last 3 rows in history, compute the prior-year date (row_date - 364 days)
       and look up admissions within ±7 days.
     - Collect all valid (current, prior) pairs where prior > 0.
     - Compute smoothed_ratio = mean(current_i / prior_i) over valid pairs.
     - If at least 1 valid pair exists: prediction = seasonal_target * smoothed_ratio.
     - If no valid pairs: fall back to single-point ratio (last_obs * seasonal_target / seasonal_recent),
       or seasonal_target if seasonal_recent is None or 0.
  5. If target_lag_days > 42 (long-lag branch): use parent's peak ratio scaling logic.
  6. Clamp to max(0, prediction), ensure finite.

Rationale:
  The parent uses a single-point ratio (last_obs / seasonal_recent) which is sensitive to one
  week's noise. In the short-lag case, recent values can be rapidly changing (e.g., 46, 63, 95, 182),
  where a single week's deviation can significantly shift the ratio. Smoothing over 3 weeks where
  both years have data provides a more robust intensity estimate, reducing variance from anomalous
  individual weeks, particularly in early-season weeks when absolute values are small and ratio
  noise is high.

Control input trace:
  target_end_date = 2024-11-23
  last_observed_date = 2024-11-09, last_observed_value = 182
  target_lag_days = 14 (short-lag branch)
  target_last_year = 2024-11-23 - 364 = 2023-11-25, seasonal_target = 534
  Last 3 rows: 2024-10-26 (63), 2024-11-02 (95), 2024-11-09 (182)
  Prior-year lookups:
    2024-10-26 - 364 = 2023-10-28 → look up ±7 days (likely found in history)
    2024-11-02 - 364 = 2023-11-04 → look up ±7 days (likely found in history)
    2024-11-09 - 364 = 2023-11-11 → found 427
  At least 1 valid pair confirmed (182/427 ≈ 0.426).
  smoothed_ratio will be positive and < 1.0 (current Nov 2024 values well below Nov 2023).
  prediction = 534 * smoothed_ratio → positive and finite.
"""

import json
import math
import os

import pandas as pd


def find_admissions_near_date(df, target_date, max_days=7):
    """Find admissions for a date matching exactly or within max_days. Returns None if not found."""
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_observed_date).days

        # Find seasonal_target (last year's value at target week)
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_admissions_near_date(df, target_last_year)

        if seasonal_target is None:
            # Fallback: use last observed value
            prediction = last_observed_value
        elif target_lag_days <= 42:
            # Short-lag: smoothed YoY ratio over last 3 rows
            valid_ratios = []
            last_3 = df.tail(3)
            for _, row in last_3.iterrows():
                row_date = row["date"]
                row_val = float(row["admissions"])
                prior_date = row_date - pd.Timedelta(days=364)
                prior_val = find_admissions_near_date(df, prior_date)
                if prior_val is not None and prior_val > 0:
                    valid_ratios.append(row_val / prior_val)

            if len(valid_ratios) >= 1:
                smoothed_ratio = sum(valid_ratios) / len(valid_ratios)
                prediction = seasonal_target * smoothed_ratio
            else:
                # Fallback: single-point ratio (parent behavior)
                recent_last_year = last_observed_date - pd.Timedelta(days=364)
                seasonal_recent = find_admissions_near_date(df, recent_last_year)
                if seasonal_recent is not None and seasonal_recent > 0:
                    prediction = last_observed_value * (
                        seasonal_target / seasonal_recent
                    )
                else:
                    prediction = seasonal_target
        else:
            # Long-lag: season intensity scaling via peak ratio (parent logic unchanged)
            df_work = df.copy()
            df_work["flu_year"] = df_work["date"].apply(
                lambda d: d.year if d.month >= 10 else d.year - 1
            )

            # Get unique flu years present, sorted ascending
            flu_years = sorted(df_work["flu_year"].unique())

            if len(flu_years) >= 2:
                current_flu_year = flu_years[-1]
                prev_flu_year = flu_years[-2]

                peak_current = float(
                    df_work.loc[
                        df_work["flu_year"] == current_flu_year, "admissions"
                    ].max()
                )
                peak_prev = float(
                    df_work.loc[
                        df_work["flu_year"] == prev_flu_year, "admissions"
                    ].max()
                )

                if peak_prev > 0:
                    prediction = seasonal_target * (peak_current / peak_prev)
                else:
                    prediction = seasonal_target
            else:
                # Not enough flu years to compute ratio; fall back to seasonal naive
                prediction = seasonal_target

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
