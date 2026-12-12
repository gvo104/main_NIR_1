"""
Log-linear trend extrapolation blended with persistence for weekly CA influenza
hospital admissions (short-lag branch), with prior-year same-week for long lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * If any y <= 0, fall back to persistence (last_value).
  * Otherwise fit log(1+y) vs x (day-offsets from first date in window) via
    np.polyfit(x, log(1+y), 1).
  * If slope_log > 0:
    - pred_exp = exp(intercept_log + slope_log * x_target) - 1, clamped to >= 0.
    - Compute R2 of the log-linear fit.
    - Blend weight w = 0.3 + 0.4 * R2 (range 0.3-0.7).
    - prediction = w * pred_exp + (1 - w) * last_value.
  * If slope_log <= 0: prediction = last_value.
  * If polyfit raises or produces non-finite values: prediction = last_value.
- If lag_days > 28 (long lag):
  * Use the nearest prior-year same-week observation (target_end_date - 364 days)
    within 7 days; if none found, use the overall median.
- Clamp final prediction to [0, inf].

Applicability: Influenza admissions grow approximately exponentially during the
rising phase. A log-linear fit captures this acceleration, producing higher
predictions than a linear blend when growth is rapid and sustained, reducing
under-prediction during steep uptrends.

Deviation from parent: Replaces the linear OLS trend in the short-lag branch
with a log-linear fit on log(1+y), blended with persistence using an R2-weighted
coefficient. All other logic (long-lag branch, clamping, output) remains
identical to the parent.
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
            # Short lag: log-linear trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                # Check if any y <= 0; if so, fall back to persistence
                y_raw = window["admissions"].astype(float).values
                if np.any(y_raw <= 0):
                    prediction = last_value
                else:
                    # Use actual day-offsets from the first date in the window
                    first_date_in_window = window["date"].iloc[0]
                    x = (
                        (window["date"] - first_date_in_window)
                        .dt.days.astype(float)
                        .values
                    )
                    log1p_y = np.log1p(y_raw)

                    try:
                        # Fit log(1+y) = intercept_log + slope_log * x
                        coeffs = np.polyfit(x, log1p_y, 1)
                        slope_log = coeffs[0]
                        intercept_log = coeffs[1]

                        if not (np.isfinite(slope_log) and np.isfinite(intercept_log)):
                            raise ValueError("Non-finite coefficients")

                        if slope_log > 0:
                            x_target = (target_end_date - first_date_in_window).days
                            pred_exp = (
                                np.exp(intercept_log + slope_log * x_target) - 1.0
                            )
                            pred_exp = max(0.0, pred_exp)

                            if not np.isfinite(pred_exp):
                                prediction = last_value
                            else:
                                # Compute R2 of the log-linear fit
                                predicted_log = intercept_log + slope_log * x
                                ss_res = np.sum((log1p_y - predicted_log) ** 2)
                                ss_tot = np.sum((log1p_y - np.mean(log1p_y)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0  # trivial case: all values identical

                                # Clamp R2 to [0, 1] for safety
                                r2 = max(0.0, min(1.0, r2))

                                # Blend weight: 0.3 to 0.7
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_exp + (1.0 - w) * last_value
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
