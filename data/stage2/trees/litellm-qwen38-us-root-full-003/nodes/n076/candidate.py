#!/usr/bin/env python3
"""
Short-Lag Log-Linear Persistence Blend for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Log-linear trend extrapolation blended with persistence.
  (1) Take the last min(6, n) observations.
  (2) If n >= 3 and all admissions in this window are > 0, fit OLS to
      log(admissions) versus t = (date - first_window_date).days / 7.
  (3) Set trend = exp(a + b * t_target) where t_target = (target_end_date - first_window_date).days / 7.
  (4) If S_tt == 0, trend is nonfinite, or any window value <= 0, fall back to the
      parent linear OLS trend on the last min(8, n) rows; if that is nonfinite,
      fall back to the last observed value.
  (5) prediction = 0.5 * last_value + 0.5 * trend, clamped to max(0, prediction).

- Long-lag regime (gap_days > 28): Bounded seasonal ratio scaling with median analogue
  (unchanged from parent).

The key change from the parent is in the short-lag branch: instead of a raw linear
OLS trend, we fit a log-linear model to capture geometric (multiplicative) growth
patterns common in influenza seasons. The 50/50 blend with the last observed value
anchors the forecast to the current level, reducing over-extrapolation risk while
still capturing accelerating trends.

Applicability: Best for short-lag origins (target within 28 days of last observation)
where influenza admissions are in an accelerating phase. The log-linear model captures
the ratio structure of exponential growth that linear models miss.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[-1])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_value = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: Bounded seasonal ratio scaling with median analogue (unchanged from parent)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            top3 = diffs_a.nsmallest(3)
            A = float(history.loc[top3.index, "admissions"].median())

            if not np.isfinite(A):
                A = last_obs_value

            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            if B > 0 and np.isfinite(B):
                raw_ratio = last_obs_value / B
                adjusted_ratio = float(np.clip(raw_ratio, 0.5, 2.0))
                prediction = A * adjusted_ratio
            else:
                prediction = A

            prediction = max(0.0, prediction)
        else:
            # Short-lag: Log-linear persistence blend
            N_log = min(6, n)
            window_log = history.iloc[-N_log:].reset_index(drop=True)
            y_log = window_log["admissions"].values.astype(float)

            log_trend = None

            # Check if all values in the log window are > 0 and n >= 3
            if n >= 3 and np.all(y_log > 0):
                first_of_window = window_log["date"].iloc[0]
                t = (
                    (window_log["date"] - first_of_window).dt.days / 7.0
                ).values.astype(float)
                t_target = (target_end_date - first_of_window).days / 7.0

                log_y = np.log(y_log)

                t_mean = t.mean()
                log_y_mean = log_y.mean()

                S_tt = np.sum((t - t_mean) ** 2)
                S_ty = np.sum((t - t_mean) * (log_y - log_y_mean))

                if S_tt > 0:
                    b = S_ty / S_tt
                    a = log_y_mean - b * t_mean
                    trend_val = np.exp(a + b * t_target)
                    if np.isfinite(trend_val) and trend_val >= 0:
                        log_trend = float(trend_val)

            # Fallback: parent linear OLS on last min(8, n) rows
            if log_trend is None:
                N_lin = min(8, n)
                window_lin = history.iloc[-N_lin:].reset_index(drop=True)
                y_lin = window_lin["admissions"].values.astype(float)
                first_of_window_lin = window_lin["date"].iloc[0]
                t_target_lin = (target_end_date - first_of_window_lin).days / 7.0

                t_lin = np.arange(N_lin, dtype=float)

                t_mean_lin = t_lin.mean()
                y_mean_lin = y_lin.mean()

                S_tt_lin = np.sum((t_lin - t_mean_lin) ** 2)
                S_ty_lin = np.sum((t_lin - t_mean_lin) * (y_lin - y_mean_lin))

                if S_tt_lin == 0:
                    log_trend = max(0.0, y_mean_lin)
                else:
                    b_lin = S_ty_lin / S_tt_lin
                    a_lin = y_mean_lin - b_lin * t_mean_lin
                    pred_lin = a_lin + b_lin * t_target_lin
                    if np.isfinite(pred_lin):
                        log_trend = max(0.0, pred_lin)
                    else:
                        log_trend = last_obs_value

            # Final blend: 50% last value + 50% trend
            prediction = 0.5 * last_obs_value + 0.5 * log_trend
            prediction = max(0.0, prediction)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
