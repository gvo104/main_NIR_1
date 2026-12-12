```python
"""
Linear OLS trend extrapolation blended with persistence for weekly CA influenza
hospital admissions (short-lag branch), with prior-year same-week for long lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * If any y <= 0 or window size < 3, fall back to persistence (last_value).
  * Otherwise fit y = a + b*x via np.polyfit where x is day-offset from the
    first date in the window.
  * If b > 0:
    - pred_trend = a + b * x_target, clamped to >= 0.
    - Compute R2 of the linear fit (1 - ss_res/ss_tot; fallback R2=1 if ss_tot < 1e-12).
    - Blend weight w = 0.3 + 0.4 * clamp(R2, 0, 1).
    - prediction = w * pred_trend + (1 - w) * last_value.
  * If b <= 0: prediction = last_value.
  * If polyfit raises or produces non-finite values: prediction = last_value.
- If lag_days > 28 (long lag):
  * Use the nearest prior-year same-week observation (target_end_date - 364 days)
    within 7 days; if none found, use the overall median.
- Clamp final prediction to [0, inf].
- Fallback: any exception yields last_value (or 0 if n==0).

Applicability: During moderate weekly growth typical of CA flu onset, a linear
trend on raw admissions produces less aggressive predictions than a log-linear
fit, better matching actual week-over-week increments and reducing MAE on
short-lag origins.

Deviation from parent (n016): Replaces the log-linear fit on log(1+y) in the
short-lag branch with a linear OLS fit on raw admissions. The blend weight
formula and long-lag logic remain identical.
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
            # Short lag: linear OLS trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                y_raw = window["admissions"].astype(float).values

                if np.any(y_raw <= 0):
                    prediction = last_value
                else:
                    # Day-offsets from the first date in the window
                    first_date_in_window = window["date"].iloc[0]
                    x = (
                        (window["date"] - first_date_in_window)
                        .dt.days.astype(float)
                        .values
                    )

                    try:
                        # Fit y = a + b * x
                        coeffs = np.polyfit(x, y_raw, 1)
                        slope = coeffs[0]
                        intercept = coeffs[1]

                        if not (np.isfinite(slope) and np.isfinite(intercept)):
                            raise ValueError("Non-finite coefficients")

                        if slope > 0:
                            x_target = (target_end_date - first_date_in_window).days
                            pred_trend = intercept + slope * x_target
                            pred_trend = max(0.0, pred_trend)

                            if not np.isfinite(pred_trend):
                                prediction = last_value
                            else:
                                # Compute R2 of the linear fit
                                predicted = intercept + slope * x
                                ss_res = np.sum((y_raw - predicted) ** 2)
                                ss_tot = np.sum((y_raw - np.mean(y_raw)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0  # trivial case: all values identical

                                # Clamp R2 to [0, 1] for safety
                                r2 = max(0.0, min(1.0, r2))

                                # Blend weight: 0.3 to 0.7
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_trend + (1.0 - w) * last_value
                        else:
                            # Non-positive slope: use persistence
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