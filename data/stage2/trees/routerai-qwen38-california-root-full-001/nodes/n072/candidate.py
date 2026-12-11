"""
Short-lag linear-trend plus seasonal-ratio blend for weekly CA influenza
hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  1. Trend candidate: Use last min(6, n) rows. If at least 3 rows, fit a
     linear least-squares line of admissions vs days since first row.
     If slope > 0 and coefficients finite, extrapolate to target_end_date,
     clamp at 0, compute R2 on the window (R2=1 if total SS is 0),
     set w = 0.3 + 0.4*max(0,min(1,R2)), trend = w*extrapolation + (1-w)*last_value.
     Otherwise trend = last_value.
  2. Seasonal candidate: Find nearest history date to target_end_date - 364d
     within 7d as base (earliest date on ties). Find nearest date to
     last_date - 364d within 14d as prior_same. If both exist, prior_same > 0,
     ratio = last_value/prior_same is finite, and 0.5 <= ratio <= 2.0,
     seasonal = base * ratio. Otherwise seasonal = None.
  3. If seasonal is finite, prediction = 0.5*seasonal + 0.5*trend.
     Otherwise prediction = trend.
- If lag_days > 28 (long lag): Same seasonal-ratio adjustment as parent.

Applicability: Captures both within-season momentum (linear trend) and
inter-season intensity (prior-year target scaled by same-week ratio) for
short-lag origins. Falls back to trend-only when seasonal data are missing
or the ratio is outside the moderate range [0.5, 2.0].

Deviation from parent: Replaces the log-linear short-lag branch with a
linear trend blended with a seasonal-ratio candidate, per direction n035-d000.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_date(df_dates, target_date, max_days, use_earliest_on_ties=True):
    """Find the index of the nearest date to target_date within max_days.
    On ties, return earliest date if use_earliest_on_ties else latest."""
    diffs = (df_dates - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None
    mask = diffs == min_diff
    candidates = np.where(mask.values)[0]
    if use_earliest_on_ties:
        return int(candidates[0])
    else:
        return int(candidates[-1])


def main():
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
            # === SHORT LAG BRANCH ===

            # --- Trend candidate (linear) ---
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                y_raw = window["admissions"].astype(float).values
                first_date_in_window = window["date"].iloc[0]
                x = (window["date"] - first_date_in_window).dt.days.astype(float).values

                try:
                    coeffs = np.polyfit(x, y_raw, 1)
                    slope = coeffs[0]
                    intercept = coeffs[1]

                    if np.isfinite(slope) and np.isfinite(intercept) and slope > 0:
                        x_target = (target_end_date - first_date_in_window).days
                        extrapolation = intercept + slope * x_target
                        extrapolation = max(0.0, extrapolation)

                        if not np.isfinite(extrapolation):
                            trend = last_value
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
                            trend = w * extrapolation + (1.0 - w) * last_value
                    else:
                        trend = last_value
                except Exception:
                    trend = last_value
            else:
                trend = last_value

            # --- Seasonal candidate ---
            seasonal = None

            prior_year_target = target_end_date - pd.Timedelta(days=364)
            base_idx = find_nearest_date(
                df["date"], prior_year_target, 7, use_earliest_on_ties=True
            )

            prior_same_date = last_date - pd.Timedelta(days=364)
            prior_same_idx = find_nearest_date(
                df["date"], prior_same_date, 14, use_earliest_on_ties=False
            )

            if base_idx is not None and prior_same_idx is not None:
                base_val = float(df["admissions"].iloc[base_idx])
                prior_same_val = float(df["admissions"].iloc[prior_same_idx])

                if prior_same_val > 0:
                    ratio = last_value / prior_same_val
                    if np.isfinite(ratio) and 0.5 <= ratio <= 2.0:
                        seasonal = base_val * ratio

            # --- Combine ---
            if seasonal is not None and np.isfinite(seasonal):
                prediction = 0.5 * seasonal + 0.5 * trend
            else:
                prediction = trend

        else:
            # === LONG LAG BRANCH (unchanged from parent) ===
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                base_pred = float(df["admissions"].iloc[min_diff_pos])
            else:
                base_pred = float(df["admissions"].median())

            prior_same_point_date = last_date - pd.Timedelta(days=364)
            date_diffs2 = (df["date"] - prior_same_point_date).abs()
            min_diff_pos2 = int(date_diffs2.values.argmin())
            min_diff2 = date_diffs2.iloc[min_diff_pos2]

            if min_diff2 <= pd.Timedelta(days=14):
                prior_same_point_value = float(df["admissions"].iloc[min_diff_pos2])
                if prior_same_point_value > 0:
                    ratio = last_value / prior_same_point_value
                    if 0.5 <= ratio <= 2.0:
                        prediction = base_pred * ratio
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

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
