"""
Seasonal-ratio scaled linear OLS trend for weekly CA influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * If any y <= 0 or window size < 3, fall back to persistence (last_value).
  * Otherwise fit y = a + b*x via np.polyfit where x is day-offset from the
    first date in the window.
  * If b > 0:
    - pred_trend = a + b * x_target, clamped to >= 0.
    - Find prior-year same-week: search for an observation within ±7 days of
      (target_end_date - 364 days). If found and value > 0, compute
      seasonal_ratio = mean(last 3 weeks' admissions) / prior_year_value,
      clamped to [0.3, 3.0]. Scale pred_trend by this ratio.
    - If prior-year same-week not found or its value is 0, use unadjusted
      pred_trend (parent behavior).
    - Compute R2 of the linear fit.
    - Blend weight w = 0.3 + 0.4 * clamp(R2, 0, 1).
    - prediction = w * pred_trend_adjusted + (1 - w) * last_value.
  * If b <= 0: prediction = last_value.
  * If polyfit raises or produces non-finite values: prediction = last_value.
- If lag_days > 28 (long lag):
  * Use the nearest prior-year same-week observation (target_end_date - 364 days)
    within 7 days; if none found, use the overall median.
- Clamp final prediction to [0, inf].
- Fallback: any exception yields last_value (or 0 if n==0).

Applicability: During flu season onset, the current season's severity may differ
substantially from the prior year. Scaling the linear trend by the ratio of the
current 3-week mean to the prior-year same-week value adjusts for this level
shift, reducing over-prediction when the current season runs below last year
and vice versa.

Deviation from parent (n034): Adds seasonal-ratio scaling to the trend component
in the short-lag branch. When the prior-year same-week observation is available
and positive, the trend prediction is multiplied by the clamped ratio before
blending with persistence. The long-lag branch and all other logic remain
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
                                # Seasonal-ratio scaling
                                pred_trend_adjusted = pred_trend

                                # Find prior-year same-week:
                                # target_end_date - 364 days, within ±7 days
                                prior_year_target = target_end_date - pd.Timedelta(
                                    days=364
                                )
                                date_diffs = (df["date"] - prior_year_target).abs()
                                min_diff_pos = int(date_diffs.values.argmin())
                                min_diff = date_diffs.iloc[min_diff_pos]

                                if min_diff <= pd.Timedelta(days=7):
                                    prior_year_value = float(
                                        df["admissions"].iloc[min_diff_pos]
                                    )

                                    if prior_year_value > 0:
                                        # Mean of last 3 weeks
                                        last_3 = (
                                            df["admissions"]
                                            .iloc[-3:]
                                            .astype(float)
                                            .values
                                        )
                                        current_3_mean = float(np.mean(last_3))

                                        if current_3_mean > 0:
                                            seasonal_ratio = (
                                                current_3_mean / prior_year_value
                                            )
                                            seasonal_ratio = max(
                                                0.3, min(3.0, seasonal_ratio)
                                            )
                                            pred_trend_adjusted = (
                                                pred_trend * seasonal_ratio
                                            )
                                            pred_trend_adjusted = max(
                                                0.0, pred_trend_adjusted
                                            )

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
                                prediction = (
                                    w * pred_trend_adjusted + (1.0 - w) * last_value
                                )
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
