"""
Long-lag local prior-year linear season with short-lag OLS trend.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin): fit OLS linear regression on the last up-to-6
  rows of history, using actual day offsets from the first selected row as x and
  admissions as y. Extrapolate to the target date. Clip at 0.
  If fewer than 3 rows available, fall back to the last observed value.
- If lag > 28 (long-lag origin): use a local OLS trend around the annual
  analogue date (target_end_date - 364 days):
    1. Find all rows where |date - analogue_date| <= 21 days.
    2. If count >= 2 and date variance > 0: fit OLS admissions ~ day_offset
       (day_offset = (date - analogue_date).days). Prediction = intercept
       (the fitted value at the analogue date itself, i.e. day_offset = 0).
    3. If count == 1: prediction = that row's admissions.
    4. If date variance is zero (all same date): use median of selected rows.
    5. If count == 0: fall back to parent long-lag chain:
       - median within ±35 days of analogue
       - previous-year same month ±1 month median
       - median of last 52 rows
       - 0 for empty history
    6. If the local OLS prediction is nonfinite or negative, use the median
       of the selected local rows if available, otherwise use the fallback.

Rationale: For long-lag origins (lag > 28), the parent's broad seasonal median
can yield repeated long-lag forecasts for nearby target dates and ignores the
previous-year trend around the analogue. Fitting a local OLS trend to
previous-year rows within 21 days of target_end_date-364d and evaluating at
the exact analogue gives date-specific seasonal predictions, reducing repeated
predictions and using the local prior-year seasonal shape at the long lead time.
"""

import json
import os
import numpy as np
import pandas as pd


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
    lag = (target_end_date - last_observed_date).days

    if lag <= 28:
        # Short-lag: trend extrapolation on recent observations
        n = min(6, len(df))
        if n < 3:
            prediction = float(df.iloc[-1]["admissions"])
        else:
            recent = df.tail(n).reset_index(drop=True)
            first_date = recent.iloc[0]["date"]
            x = (recent["date"] - first_date).dt.days.values.astype(float)
            y = recent["admissions"].values.astype(float)

            # OLS linear fit: y = slope * x + intercept
            slope, intercept = np.polyfit(x, y, 1)

            # Target x: days from first selected date to target_end_date
            target_x = float((target_end_date - first_date).days)

            prediction = intercept + slope * target_x
            prediction = max(0.0, prediction)
    else:
        # Long-lag: local prior-year linear season
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Step 1: Find all rows within ±21 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        candidates_21 = df[mask_21]

        if len(candidates_21) >= 2:
            # Check date variance
            day_offsets = (candidates_21["date"] - analogue_date).dt.days.values.astype(
                float
            )
            if np.var(day_offsets) > 0:
                # Fit OLS: admissions ~ day_offset
                y = candidates_21["admissions"].values.astype(float)
                slope, intercept = np.polyfit(day_offsets, y, 1)
                prediction = intercept  # Evaluate at day_offset = 0 (analogue date)

                # If nonfinite or negative, fall back to median of selected rows
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = float(candidates_21["admissions"].median())
            else:
                # All same date, use median
                prediction = float(candidates_21["admissions"].median())
        elif len(candidates_21) == 1:
            prediction = float(candidates_21["admissions"].iloc[0])
        else:
            # Step 2: Widen to ±35 days
            mask_35 = date_diffs <= pd.Timedelta(days=35)
            candidates_35 = df[mask_35]

            if len(candidates_35) >= 1:
                prediction = float(candidates_35["admissions"].median())
            else:
                # Step 3: Same month ±1 month in previous year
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
                    # Step 4: Median of last 52 rows
                    last52 = df.tail(52)
                    prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df.iloc[-1]["admissions"])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
