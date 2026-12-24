"""
Quadratic trend for short-lag origins with seasonal fallback for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Select last min(6, len(df)) rows.
  2. If fewer than 4 rows, fall back to parent's damped trend.
  3. Compute x = day-offsets from first selected row, y = admissions.
  4. Fit quadratic: np.polyfit(x, y, 2) -> [a, b, c].
  5. Compute x_target = (target_end_date - first_selected_date).days.
  6. If a > 0 (convex/accelerating): prediction = a*x_target^2 + b*x_target + c, clip at 0.
  7. If a <= 0 (concave or linear): fall back to parent's damped trend
     (0.4 * OLS_slope * gap_days + last_value, clipped at 0).
  8. If prediction not finite, fall back to parent's damped trend.
- If lag > 28 (long-lag origin): annual analogue fallback chain
  (exact match, +/-7 days, same-month+/-1 prev year median, last-52 median).
- Fallback: if no rows at all, prediction = 0.

Rationale: During the rising phase of flu season, the recent trajectory often
shows positive acceleration (convex shape). A quadratic OLS fit captures this
curvature and produces a higher prediction than the linear damped trend. When
the quadratic coefficient is non-positive (deceleration or linear), we fall
back to the damped linear trend to avoid over-extrapolation.
"""

import json
import os
import numpy as np
import pandas as pd


def damped_trend_fallback(recent, last_observed_date, target_end_date):
    """Parent's damped linear trend: last_value + 0.4 * slope * gap_days."""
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
            # Short-lag: quadratic trend with damped fallback
            n = min(6, len(df))
            if n < 4:
                # Not enough rows for quadratic; use parent's damped trend
                prediction = damped_trend_fallback(
                    df, last_observed_date, target_end_date
                )
            else:
                recent = df.tail(n).reset_index(drop=True)
                first_date = recent.iloc[0]["date"]
                x = (recent["date"] - first_date).dt.days.values.astype(float)
                y = recent["admissions"].values.astype(float)

                # Fit quadratic: y = a*x^2 + b*x + c
                coeffs = np.polyfit(x, y, 2)
                a, b, c = coeffs[0], coeffs[1], coeffs[2]

                x_target = float((target_end_date - first_date).days)

                if a > 0:
                    # Convex/accelerating: use quadratic extrapolation
                    prediction = a * x_target**2 + b * x_target + c
                    prediction = max(0.0, prediction)
                    if not np.isfinite(prediction):
                        prediction = damped_trend_fallback(
                            recent, last_observed_date, target_end_date
                        )
                else:
                    # Concave or linear: fall back to damped trend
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
