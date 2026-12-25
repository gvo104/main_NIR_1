

```python
"""
Recent trend extrapolation with seasonal fallback.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin): fit OLS linear regression on the last up-to-6
  rows of history, using actual day offsets from the first selected row as x and
  admissions as y. Extrapolate to the target date. Clip at 0.
  If fewer than 3 rows available, fall back to the last observed value.
- If lag > 28 (long-lag origin): use the annual analogue (target_end_date - 364
  days) with a fallback chain: exact match, ±7 days, same-month±1 previous year
  median, last-52 median.

Rationale: The parent (annual analogue, MAE 9213.83) underperforms the simple
persistence baseline (MAE 6332.71) because on 28 of 35 origins the last
observation is only ~14 days before the target, and a linear trend on recent
data captures the current trajectory far better than a 52-week-prior analogue.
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
        # Long-lag: annual analogue with fallback chain
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Fallback 1: Exact match
        exact = df[df["date"] == analogue_date]
        if len(exact) > 0:
            prediction = float(exact.iloc[0]["admissions"])
        else:
            # Fallback 2: Closest date within ±7 days
            date_diffs = (df["date"] - analogue_date).abs()
            mask = date_diffs <= pd.Timedelta(days=7)
            candidates = df[mask]
            if len(candidates) > 0:
                closest_idx = date_diffs[mask].idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback 3: Median of same month ±1 month in previous year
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
                    # Fallback 4: Median of last 52 rows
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
```