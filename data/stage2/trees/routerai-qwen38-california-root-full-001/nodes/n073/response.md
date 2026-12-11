```python
"""
Long-lag bounded season-ratio instead of ratio gate for weekly CA influenza
hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Log-linear trend extrapolation blended with persistence (unchanged from parent).
- If lag_days > 28 (long lag):
  1. prior_year_target = target_end_date - 364 days.
     Locate nearest observation to prior_year_target within 7 days (earliest on ties).
     If found, base_pred = that observation's value.
     If not found, base_pred = median of all observations.
  2. last_obs_date, last_obs_value = last row in history.
     prior_same_point_date = last_obs_date - 364 days.
     Locate nearest observation to prior_same_point_date within 14 days (earliest on ties).
  3. If prior_same_point found and its value > 0:
       ratio = last_obs_value / prior_same_point_value
       If ratio is finite: factor = clip(ratio, 0.5, 2.0), prediction = base_pred * factor
       If ratio is non-finite: prediction = base_pred
     If prior_same_point not found or value <= 0: prediction = base_pred
- Clamp final prediction to [0, inf].

Applicability: When the current season's level at the last observed calendar
point differs from the prior year's level at the same point, scaling the
prior-year target-week value by the clipped ratio corrects for inter-season
intensity differences. Clipping to [0.5, 2.0] limits damage from extreme or
noisy ratios while still producing a case-specific correction. This improves
on the parent's binary gate (which discards the signal entirely when ratio
is outside [0.5, 2.0]).

Deviation from parent: Replaces the ratio gate (which falls back to base_pred
when ratio is outside [0.5, 2.0]) with a clipped multiplication (always
applies base_pred * clip(ratio, 0.5, 2.0) when a valid ratio exists). The
short-lag branch remains identical to the parent.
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
                y_raw = window["admissions"].astype(float).values
                if np.any(y_raw <= 0):
                    prediction = last_value
                else:
                    first_date_in_window = window["date"].iloc[0]
                    x = (
                        (window["date"] - first_date_in_window)
                        .dt.days.astype(float)
                        .values
                    )
                    log1p_y = np.log1p(y_raw)

                    try:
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
                                predicted_log = intercept_log + slope_log * x
                                ss_res = np.sum((log1p_y - predicted_log) ** 2)
                                ss_tot = np.sum((log1p_y - np.mean(log1p_y)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0

                                r2 = max(0.0, min(1.0, r2))
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_exp + (1.0 - w) * last_value
                        else:
                            prediction = last_value
                    except Exception:
                        prediction = last_value
            else:
                prediction = last_value
        else:
            # Long lag: bounded season-ratio adjustment
            # Step 1: Find prior-year target observation
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                base_pred = float(df["admissions"].iloc[min_diff_pos])
            else:
                base_pred = float(df["admissions"].median())

            # Step 2: Find prior-year same-point as last observation
            prior_same_point_date = last_date - pd.Timedelta(days=364)
            date_diffs2 = (df["date"] - prior_same_point_date).abs()
            min_diff_pos2 = int(date_diffs2.values.argmin())
            min_diff2 = date_diffs2.iloc[min_diff_pos2]

            if min_diff2 <= pd.Timedelta(days=14):
                prior_same_point_value = float(df["admissions"].iloc[min_diff_pos2])
                if prior_same_point_value > 0:
                    ratio = last_value / prior_same_point_value
                    if np.isfinite(ratio):
                        factor = float(np.clip(ratio, 0.5, 2.0))
                        prediction = base_pred * factor
                    else:
                        prediction = base_pred
                else:
                    prediction = base_pred
            else:
                prediction = base_pred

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