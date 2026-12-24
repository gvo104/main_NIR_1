"""
Seasonal ratio for short-lag origins with local prior-year OLS for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  a. Compute linear_trend: OLS on last up-to-6 rows, extrapolate to target, clip at 0.
  b. Compute seasonal_ratio prediction:
     - ref_last_date = last_observed_date - 364 days. Find closest row within ±7 days.
     - ref_target_date = target_end_date - 364 days. Find closest row within ±7 days.
     - If both found and prev_last > 0: ratio = last_admissions / prev_last;
       seasonal_pred = ratio * prev_target, clipped at 0.
     - If either not found or prev_last == 0: seasonal_pred = linear_trend (fallback).
  c. Final prediction = 0.5 * seasonal_pred + 0.5 * linear_trend.
- If lag > 28 (long-lag origin): use local OLS trend around the annual analogue
  date (target_end_date - 364 days) as in the parent implementation.

Rationale: For short-lag origins, the recent linear trend alone cannot anticipate
the seasonal peak shape. The ratio of current to previous-year admissions at the
same calendar position captures year-over-year intensity shifts. Blending this
ratio-adjusted seasonal forecast with the linear trend reduces underprediction
when the current season is stronger and overprediction when weaker.

Deviation from plan: None. The implementation follows the selected direction
exactly. The "find row within ±7 days" is implemented as finding the closest
row to the reference date among those within the ±7 day window.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_row(df, target_date, max_days=7):
    """Find the row in df whose date is closest to target_date, within max_days."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]
    if len(candidates) == 0:
        return None
    # Find the closest one
    idx = (candidates["date"] - target_date).abs().idxmin()
    return df.loc[idx]


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_observed_date = df.iloc[-1]["date"]
    last_admissions = float(df.iloc[-1]["admissions"])
    lag = (target_end_date - last_observed_date).days

    if lag <= 28:
        # Short-lag: blend seasonal ratio with linear trend

        # a. Linear trend on last up-to-6 rows
        n = min(6, len(df))
        if n < 3:
            linear_trend = last_admissions
        else:
            recent = df.tail(n).reset_index(drop=True)
            first_date = recent.iloc[0]["date"]
            x = (recent["date"] - first_date).dt.days.values.astype(float)
            y = recent["admissions"].values.astype(float)

            slope, intercept = np.polyfit(x, y, 1)
            target_x = float((target_end_date - first_date).days)
            linear_trend = intercept + slope * target_x
            linear_trend = max(0.0, linear_trend)

        # b. Seasonal ratio prediction
        ref_last_date = last_observed_date - pd.Timedelta(days=364)
        ref_target_date = target_end_date - pd.Timedelta(days=364)

        row_prev_last = find_closest_row(df, ref_last_date, max_days=7)
        row_prev_target = find_closest_row(df, ref_target_date, max_days=7)

        if row_prev_last is not None and row_prev_target is not None:
            prev_last = float(row_prev_last["admissions"])
            prev_target = float(row_prev_target["admissions"])

            if prev_last > 0:
                ratio = last_admissions / prev_last
                seasonal_pred = ratio * prev_target
                seasonal_pred = max(0.0, seasonal_pred)
            else:
                seasonal_pred = linear_trend
        else:
            seasonal_pred = linear_trend

        # c. Blend
        prediction = 0.5 * seasonal_pred + 0.5 * linear_trend

    else:
        # Long-lag: local prior-year linear season (same as parent)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        candidates_21 = df[mask_21]

        if len(candidates_21) >= 2:
            day_offsets = (candidates_21["date"] - analogue_date).dt.days.values.astype(
                float
            )
            if np.var(day_offsets) > 0:
                y = candidates_21["admissions"].values.astype(float)
                slope, intercept = np.polyfit(day_offsets, y, 1)
                prediction = intercept

                if not np.isfinite(prediction) or prediction < 0:
                    prediction = float(candidates_21["admissions"].median())
            else:
                prediction = float(candidates_21["admissions"].median())
        elif len(candidates_21) == 1:
            prediction = float(candidates_21["admissions"].iloc[0])
        else:
            # Widen to ±35 days
            mask_35 = date_diffs <= pd.Timedelta(days=35)
            candidates_35 = df[mask_35]

            if len(candidates_35) >= 1:
                prediction = float(candidates_35["admissions"].median())
            else:
                # Same month ±1 month in previous year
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
                    prediction = float(candidates3["admissions"].median())
                else:
                    # Median of last 52 rows
                    last52 = df.tail(52)
                    prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = last_admissions

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
