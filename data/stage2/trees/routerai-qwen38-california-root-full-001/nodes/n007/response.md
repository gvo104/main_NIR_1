```python
"""
Linear trend extrapolation blended with persistence for weekly CA influenza
hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * If the window has >= 3 points, fit a linear OLS trend using actual
    day-offsets from the first date in the window as x and admissions as y.
  * Extrapolate the trend line to x_target = (target_end_date - first_date_in_window).days.
  * If the slope b > 0 (upward trend), blend 50/50 with persistence (last value).
  * If b <= 0 (flat or declining), use persistence only to avoid aggressive
    downward extrapolation.
  * If fewer than 3 points in the window, fall back to persistence.
- If lag_days > 28 (long lag):
  * Use the nearest prior-year same-week observation (target_end_date - 364 days)
    within 7 days; if none found, use the overall median.
- Clamp final prediction to [0, inf].

Applicability: Captures upward momentum during the rising phase of influenza
season that pure persistence ignores, while limiting downside risk when the
trend is flat or declining.

Deviation: x-values use actual day-offsets from the window's first date rather
than fixed 0,7,14,... to remain consistent with x_target computed from real
dates, guarding against any irregular spacing.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short lag: linear trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                # Use actual day-offsets from the first date in the window
                first_date_in_window = window["date"].iloc[0]
                x = (window["date"] - first_date_in_window).dt.days.astype(float).values
                y = window["admissions"].astype(float).values

                try:
                    # numpy.polyfit returns [b, a] for y = a + b*x
                    coeffs = np.polyfit(x, y, 1)
                    b_slope = coeffs[0]
                    a_intercept = coeffs[1]

                    if not (np.isfinite(b_slope) and np.isfinite(a_intercept)):
                        raise ValueError("Non-finite coefficients")

                    x_target = (target_end_date - first_date_in_window).days
                    trend_pred = a_intercept + b_slope * x_target
                    trend_pred = max(0.0, trend_pred)

                    if b_slope > 0:
                        prediction = 0.5 * trend_pred + 0.5 * last_value
                    else:
                        prediction = last_value
                except Exception:
                    # Fallback if polyfit fails
                    prediction = last_value
            else:
                # Not enough points for a reliable trend
                prediction = last_value
        else:
            # Long lag: prior-year same-week within 7 days, else median
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```