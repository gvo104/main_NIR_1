

```python
"""
Damped trend blend for short-lag origins with seasonal fallback for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Select last min(6, len(df)) rows.
  2. If fewer than 3 rows, prediction = last observed value.
  3. Otherwise, compute OLS slope via np.polyfit on day-offsets from first
     selected row vs admissions.
  4. Compute gap_days = (target_end_date - last_observed_date).days.
  5. prediction = last_value + 0.4 * slope * gap_days.
  6. Clip at 0.
- If lag > 28 (long-lag origin): retain parent's annual analogue fallback chain
  unchanged (exact match, ±7 days, same-month±1 prev year median, last-52 median).
- Fallback: if no rows at all, prediction = 0.

Rationale: The parent's full OLS extrapolation overshoots on some short-lag
origins, making it worse than persistence (6423.67 vs 6332.71 MAE). Damping
the trend adjustment to 40% of the full extrapolation keeps the prediction
closer to the last observed value while retaining directional signal, expected
to reduce MAE toward or below the persistence baseline.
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

    if len(df) == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        lag = (target_end_date - last_observed_date).days

        if lag <= 28:
            # Short-lag: damped trend extrapolation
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

                # Damped prediction: last_value + 0.4 * slope * gap_days
                last_value = float(recent.iloc[-1]["admissions"])
                gap_days = float((target_end_date - last_observed_date).days)
                prediction = last_value + 0.4 * slope * gap_days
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
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```