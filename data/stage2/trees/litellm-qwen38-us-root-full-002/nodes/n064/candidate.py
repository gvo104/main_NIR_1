"""
Seasonally-detrended linear trend for one-week-ahead flu hospital admission forecasting.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Select last min(6, len(df)) rows as 'recent'.
  2. For each row in recent, compute analogue_date = row_date - 364 days and look up
     that exact date in the full history.
  3. Collect (date, current, analogue, diff) pairs where both values exist. Need >= 4.
  4. If >= 4 pairs: fit OLS linear on (x = day offset from first pair, y = diff).
     Extrapolate to x_target = (target_end_date - first_pair_date).days.
     Get seasonal_target via lookup at (target_end_date - 364d) with +/-7d fallback,
     then same-month prev-year median, then last-52 median.
     prediction = seasonal_target + extrapolated_diff, clipped at 0.
  5. If < 4 pairs: fall back to damped trend (last_value + 0.4 * slope * gap_days).
- If lag > 28 (long-lag origin): annual analogue fallback chain
  (exact match at target-364d, +/-7d, same-month prev-year median, last-52 median).
- Fallback: if no rows at all, prediction = 0.

Rationale: During the steep seasonal rise of flu season, the raw quadratic/linear
trend overshoots because it conflates seasonal acceleration with genuine year-over-year
change. By computing the YoY difference (current - same-week-last-year) and fitting a
linear trend to those differences, we isolate the true YoY signal. The forecast is then
anchored to last year's level at the target week plus a small linear adjustment, which
produces more stable predictions during seasonal transitions.
"""

import json
import os
import numpy as np
import pandas as pd


def damped_trend_fallback(recent, last_observed_date, target_end_date):
    """Damped linear trend: last_value + 0.4 * slope * gap_days."""
    n = len(recent)
    if n < 3:
        return float(recent.iloc[-1]["admissions"])

    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    last_value = float(recent.iloc[-1]["admissions"])
    gap_days = float((target_end_date - last_observed_date).days)
    prediction = last_value + 0.4 * slope * gap_days
    return max(0.0, prediction)


def long_lag_prediction(df, target_end_date):
    """Annual analogue fallback chain for long-lag origins."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within +/-7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of same month +/-1 month in previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def seasonal_target_lookup(df, target_end_date):
    """Find the seasonal target value: admissions at (target_end_date - 364d) with fallbacks."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # +/-7 days: closest match
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Same month, previous year: median
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    mask3 = (df["date"].dt.month == target_month) & (df["date"].dt.year == prev_year)
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        return float(candidates3["admissions"].median())

    # Fallback: median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        lag = (target_end_date - last_observed_date).days

        if lag <= 28:
            # Short-lag: seasonally-detrended linear trend
            n = min(6, len(df))
            recent = df.tail(n).reset_index(drop=True)

            # Build exact date -> admissions lookup
            date_to_adm = dict(zip(df["date"], df["admissions"]))

            # For each recent row, find its 364-day analogue in the full history
            pairs = []
            for _, row in recent.iterrows():
                row_date = row["date"]
                analogue_date = row_date - pd.Timedelta(days=364)
                if analogue_date in date_to_adm:
                    current_val = float(row["admissions"])
                    analogue_val = float(date_to_adm[analogue_date])
                    pairs.append(
                        {
                            "date": row_date,
                            "diff": current_val - analogue_val,
                        }
                    )

            if len(pairs) >= 4:
                # Fit OLS linear on YoY differences
                pair_dates = [p["date"] for p in pairs]
                pair_diffs = np.array([p["diff"] for p in pairs], dtype=float)
                first_pair_date = pair_dates[0]

                x = np.array(
                    [(d - first_pair_date).days for d in pair_dates], dtype=float
                )
                y = pair_diffs

                slope, intercept = np.polyfit(x, y, 1)

                x_target = float((target_end_date - first_pair_date).days)
                extrapolated_diff = slope * x_target + intercept

                # Get seasonal anchor: last year's value at the target week
                seasonal_target = seasonal_target_lookup(df, target_end_date)

                prediction = seasonal_target + extrapolated_diff
                prediction = max(0.0, prediction)
            else:
                # Not enough YoY pairs: fall back to damped trend
                prediction = damped_trend_fallback(
                    recent, last_observed_date, target_end_date
                )
        else:
            # Long-lag: annual analogue with fallback chain
            prediction = long_lag_prediction(df, target_end_date)

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
