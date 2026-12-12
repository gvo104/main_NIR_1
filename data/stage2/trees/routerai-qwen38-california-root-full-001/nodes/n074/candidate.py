"""
Weekly CA influenza hospital admissions forecasting with target-phase prior-year
interpolation for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * Fit a linear OLS trend using actual day-offsets.
  * If slope > 0, blend 50/50 with persistence; else use persistence only.
- If lag_days > 28 (long lag):
  * target_prior = target_end_date - 364 days.
  * Anchor: if exact history date exists at target_prior, use its value;
    else linearly interpolate between nearest before/after dates within 42 days;
    if one side exists use it; if none within 42 days use nearest overall;
    else median of values within 42 days of target_prior; else median all; else 0.
  * Phase ratio: let phase_dates be history dates within 42 days of target_prior.
    For each phase date d with value v, find a history date within 7 days of
    d - 364 days. If matched value u > 0, add v/u to ratios.
    If at least 2 ratios exist, ratio = median clamped to [0.5, 2.0]; else ratio = 1.
  * prediction = anchor * ratio.
  * If nonfinite or negative, set 0. Clip to 10000.

Applicability: The phase-specific ratio (only dates near the target prior year)
avoids distortion from off-season values (e.g., spring lows) that a whole-season
ratio would include. This makes the forecast depend on target_end_date through
both the anchor and the ratio, breaking repeated predictions across origins.

Deviation: None from the direction specification. The 364-day offset preserves
Saturday alignment (52 weeks).
"""

import json
import os
import numpy as np
import pandas as pd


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
            # Short lag: linear trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                first_date_in_window = window["date"].iloc[0]
                x = (window["date"] - first_date_in_window).dt.days.astype(float).values
                y = window["admissions"].astype(float).values

                try:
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
                    prediction = last_value
            else:
                prediction = last_value
        else:
            # Long lag: target-phase prior-year interpolation
            target_prior = target_end_date - pd.Timedelta(days=364)

            # --- Anchor ---
            anchor = None

            # Check for exact match
            exact_mask = df["date"] == target_prior
            if exact_mask.any():
                anchor = float(df.loc[exact_mask, "admissions"].iloc[0])
            else:
                # Find nearest before and after within 42 days
                before_mask = (df["date"] < target_prior) & (
                    (target_prior - df["date"]).dt.days <= 42
                )
                after_mask = (df["date"] > target_prior) & (
                    (df["date"] - target_prior).dt.days <= 42
                )

                before_dates = df.loc[before_mask, "date"]
                before_vals = df.loc[before_mask, "admissions"].astype(float)
                after_dates = df.loc[after_mask, "date"]
                after_vals = df.loc[after_mask, "admissions"].astype(float)

                if len(before_dates) > 0 and len(after_dates) > 0:
                    # Linear interpolation between closest before and closest after
                    b_date = before_dates.iloc[-1]
                    b_val = float(before_vals.iloc[-1])
                    a_date = after_dates.iloc[0]
                    a_val = float(after_vals.iloc[0])

                    total_days = (a_date - b_date).days
                    if total_days > 0:
                        frac = (target_prior - b_date).days / total_days
                        anchor = b_val + frac * (a_val - b_val)
                    else:
                        anchor = (b_val + a_val) / 2.0
                elif len(before_dates) > 0:
                    anchor = float(before_vals.iloc[-1])
                elif len(after_dates) > 0:
                    anchor = float(after_vals.iloc[0])
                else:
                    # No dates within 42 days: use nearest overall
                    diffs = (df["date"] - target_prior).abs()
                    min_idx = diffs.idxmin()
                    anchor = float(df.loc[min_idx, "admissions"])

            # --- Phase ratio ---
            phase_mask = (df["date"] - target_prior).abs() <= pd.Timedelta(days=42)
            phase_dates = df.loc[phase_mask, "date"].values
            phase_vals = df.loc[phase_mask, "admissions"].values.astype(float)

            ratios = []
            for i in range(len(phase_dates)):
                d = pd.Timestamp(phase_dates[i])
                v = phase_vals[i]
                # Find history date within 7 days of d - 364 days
                target_d_prior = d - pd.Timedelta(days=364)
                diff_days = (df["date"] - target_d_prior).abs().dt.days
                min_diff_idx = diff_days.idxmin()
                min_diff = int(diff_days.iloc[min_diff_idx])
                if min_diff <= 7:
                    u = float(df.loc[min_diff_idx, "admissions"])
                    if u > 0:
                        ratios.append(v / u)

            if len(ratios) >= 2:
                ratio = float(np.median(ratios))
                ratio = max(0.5, min(2.0, ratio))
            else:
                ratio = 1.0

            prediction = anchor * ratio

    # Ensure nonnegative, finite, clipped
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0
    prediction = min(prediction, 10000.0)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
