"""
Multi-week seasonal ratio for short-lag origins with damped trend fallback and annual analogue for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Compute last_year_target_date = target_end_date - 364 days.
     Search history for a row with date == last_year_target_date (exact) or within ±7 days.
     Take its admissions value as LY_target.
  2. Select the last W = min(3, len(df)) rows from history.
     Compute recent_avg = mean of their admissions.
  3. For each of these W rows, compute ly_date = row_date - 364 days.
     Find each ly_value from history (exact, ±7 days).
  4. If all W ly_values are found, their mean > 0, and LY_target is not None:
     LY_recent_avg = mean of the W ly_values
     prediction = LY_target * (recent_avg / LY_recent_avg)
  5. Fallback 1: if the multi-week ratio cannot be computed, use single-ratio method:
     LY_pos = find_closest(last_observed_date - 364)
     prediction = LY_target * (last_value / LY_pos)
  6. Fallback 2: if single-ratio also fails (LY_target or LY_pos not found, or LY_pos == 0),
     use damped trend (0.4 * OLS_slope * gap_days + last_value, clipped at 0).
- If lag > 28 (long-lag origin): retain annual analogue fallback chain unchanged
  (exact 364-day match, ±7 days, same-month±1 prev-year median, last-52 median).
- If no rows at all: prediction = 0.

Rationale: Using the mean of the last 3 weeks for the ratio numerator (and the mean of
last year's same 3 weeks for the denominator) reduces sensitivity to single-week noise
and produces a more stable seasonal ratio. This is expected to reduce MAE on short-lag
origins where a single week's value is an outlier relative to the recent trend.

Control check: target_end_date=2024-11-23, last_observed_date=2024-11-09, last_value=2516.
Last 3 rows: 2024-11-09 (2516), 2024-11-02 (1440), 2024-10-26 (1070)
recent_avg = (2516+1440+1070)/3 = 1675.33
LY dates: 2023-11-11 (2776), 2023-11-04, 2023-10-28
LY_target = 2023-11-25 → 4387
prediction = 4387 * (1675.33 / LY_3wk_mean) — positive, finite, distinct from parent's ~3976.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_offset_days=7):
    """Find the admissions value for a date matching target_date exactly or within ±max_offset_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_offset_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def damped_trend_prediction(df, target_end_date, last_value):
    """Damped OLS trend extrapolation as final fallback."""
    n = min(6, len(df))
    if n < 3:
        return last_value
    recent = df.tail(n).reset_index(drop=True)
    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)
    slope, _ = np.polyfit(x, y, 1)
    gap_days = float((target_end_date - last_observed_date).days)
    return last_value + 0.4 * slope * gap_days


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_value = float(df.iloc[-1]["admissions"])
        lag = (target_end_date - last_observed_date).days

        if lag <= 28:
            # Short-lag: multi-week seasonal ratio
            last_year_target_date = target_end_date - pd.Timedelta(days=364)
            LY_target = find_closest_value(df, last_year_target_date)

            W = min(3, len(df))
            recent_rows = df.tail(W).reset_index(drop=True)
            recent_avg = float(recent_rows["admissions"].mean())

            # Find last-year values for each of the W recent rows
            ly_values = []
            for i in range(W):
                row_date = recent_rows.iloc[i]["date"]
                ly_date = row_date - pd.Timedelta(days=364)
                ly_val = find_closest_value(df, ly_date)
                ly_values.append(ly_val)

            all_found = all(v is not None for v in ly_values)
            ly_mean = float(np.mean(ly_values)) if all_found else None

            if (
                LY_target is not None
                and all_found
                and ly_mean is not None
                and ly_mean > 0
            ):
                # Main branch: multi-week seasonal ratio
                prediction = LY_target * (recent_avg / ly_mean)
            else:
                # Fallback 1: single-ratio method
                last_year_pos_date = last_observed_date - pd.Timedelta(days=364)
                LY_pos = find_closest_value(df, last_year_pos_date)
                if LY_target is not None and LY_pos is not None and LY_pos > 0:
                    prediction = LY_target * (last_value / LY_pos)
                else:
                    # Fallback 2: damped trend
                    prediction = damped_trend_prediction(
                        df, target_end_date, last_value
                    )

            prediction = max(0.0, prediction)
        else:
            # Long-lag: annual analogue with fallback chain
            analogue_date = target_end_date - pd.Timedelta(days=364)

            exact = df[df["date"] == analogue_date]
            if len(exact) > 0:
                prediction = float(exact.iloc[0]["admissions"])
            else:
                date_diffs = (df["date"] - analogue_date).abs()
                mask = date_diffs <= pd.Timedelta(days=7)
                candidates = df[mask]
                if len(candidates) > 0:
                    closest_idx = date_diffs[mask].idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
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
                        last52 = df.tail(52)
                        prediction = float(last52["admissions"].median())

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
