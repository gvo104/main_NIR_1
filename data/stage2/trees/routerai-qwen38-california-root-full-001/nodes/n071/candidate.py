"""
Harmonic seasonal regression for long-lag forecasting of weekly CA influenza
hospital admissions, blended with prior-year same-week value.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag): use parent's linear OLS trend blended with persistence.
- If lag_days > 28 (long lag):
  * Assign t = (date - first_date).days / 7.0 to each observation (week index from start).
  * Construct design matrix X with columns: [1, t, cos(2*pi*t/52), sin(2*pi*t/52),
    cos(4*pi*t/52), sin(4*pi*t/52)].
  * Fit y = X @ beta via numpy.linalg.lstsq.
  * Compute t_target = (target_end_date - first_date).days / 7.0.
  * Construct x_target and compute pred_harmonic = x_target @ beta, clamped to >= 0.
  * Compute R2 of the harmonic fit.
  * If R2 < 0 or n < 60, fall back to parent's long-lag logic
    (prior-year same-week within 7 days, else median).
  * If R2 >= 0, blend: prediction = 0.6 * pred_harmonic + 0.4 * prior_year_value
    where prior_year_value is the nearest observation to (target_end_date - 364 days)
    within 14 days; if not found, use median.
- Clamp final prediction to [0, inf].
- Fallback: any exception in the harmonic branch yields parent's long-lag prediction.

Applicability: During long-lag origins (up to 203 days), a harmonic model with
annual and semi-annual Fourier terms plus a linear trend captures the seasonal
shape and interannual level shifts visible in 83+ rows of history, producing
more accurate long-horizon forecasts than a single prior-year point.

Deviation from parent: Replaces the single prior-year point (or median fallback)
in the long-lag branch with a harmonic regression blended with the prior-year
value. The short-lag branch is unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def _parent_long_lag(df, target_end_date):
    """Parent's long-lag logic: nearest prior-year same-week within 7 days, else median."""
    prior_year_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - prior_year_target).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]

    if min_diff <= pd.Timedelta(days=7):
        return float(df["admissions"].iloc[min_diff_pos])
    else:
        return float(df["admissions"].median())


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
            # Short lag: linear OLS trend blended with persistence (parent logic unchanged)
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

                    try:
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
                                predicted = intercept + slope * x
                                ss_res = np.sum((y_raw - predicted) ** 2)
                                ss_tot = np.sum((y_raw - np.mean(y_raw)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0

                                r2 = max(0.0, min(1.0, r2))
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_trend + (1.0 - w) * last_value
                        else:
                            prediction = last_value
                    except Exception:
                        prediction = last_value
            else:
                prediction = last_value
        else:
            # Long lag: harmonic seasonal regression blended with prior-year value
            try:
                first_date = df["date"].iloc[0]
                y = df["admissions"].astype(float).values

                # Week index from start
                t = ((df["date"] - first_date).dt.days / 7.0).values

                # Construct design matrix: [1, t, cos(2*pi*t/52), sin(2*pi*t/52),
                #                           cos(4*pi*t/52), sin(4*pi*t/52)]
                X = np.column_stack(
                    [
                        np.ones(n),
                        t,
                        np.cos(2.0 * np.pi * t / 52.0),
                        np.sin(2.0 * np.pi * t / 52.0),
                        np.cos(4.0 * np.pi * t / 52.0),
                        np.sin(4.0 * np.pi * t / 52.0),
                    ]
                )

                # Fit via least squares
                beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

                if not np.all(np.isfinite(beta)):
                    raise ValueError("Non-finite beta from lstsq")

                # Compute prediction at target
                t_target = (target_end_date - first_date).days / 7.0
                x_target = np.array(
                    [
                        1.0,
                        t_target,
                        np.cos(2.0 * np.pi * t_target / 52.0),
                        np.sin(2.0 * np.pi * t_target / 52.0),
                        np.cos(4.0 * np.pi * t_target / 52.0),
                        np.sin(4.0 * np.pi * t_target / 52.0),
                    ]
                )

                pred_harmonic = float(x_target @ beta)
                pred_harmonic = max(0.0, pred_harmonic)

                if not np.isfinite(pred_harmonic):
                    raise ValueError("Non-finite harmonic prediction")

                # Compute R2 of the harmonic fit
                y_pred = X @ beta
                ss_res = np.sum((y - y_pred) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)

                if ss_tot > 1e-12:
                    r2 = 1.0 - ss_res / ss_tot
                else:
                    r2 = 1.0

                if r2 < 0 or n < 60:
                    # Fall back to parent's long-lag logic
                    prediction = _parent_long_lag(df, target_end_date)
                else:
                    # Blend with prior-year value (nearest within 14 days, else median)
                    prior_year_target = target_end_date - pd.Timedelta(days=364)
                    date_diffs = (df["date"] - prior_year_target).abs()
                    min_diff_pos = int(date_diffs.values.argmin())
                    min_diff = date_diffs.iloc[min_diff_pos]

                    if min_diff <= pd.Timedelta(days=14):
                        prior_year_value = float(df["admissions"].iloc[min_diff_pos])
                    else:
                        prior_year_value = float(df["admissions"].median())

                    prediction = 0.6 * pred_harmonic + 0.4 * prior_year_value

            except Exception:
                # Fallback: parent's long-lag logic
                prediction = _parent_long_lag(df, target_end_date)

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
