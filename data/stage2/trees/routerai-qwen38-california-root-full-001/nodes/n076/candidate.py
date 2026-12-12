"""
Weekly CA influenza hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Compute parent_short: OLS trend on last min(6,n) rows blended with persistence.
  * Compute seasonal_pred: prior-year target value scaled by ratio of current
    latest value to prior-year same-phase value (capped to [0.5, 2.0]).
  * Final = 0.5 * parent_short + 0.5 * seasonal_pred.
- If lag_days > 28 (long lag):
  * Use raw prior-year same-week value (unchanged from parent).
- Fallbacks: empty history -> 0.0; missing prior-year rows or zero denominator -> parent_short.

Applicability: The seasonal scaling captures season-to-season intensity variation
at the short-lag horizon by anchoring on the prior-year target week and adjusting
for the current season's relative strength at the same calendar phase. This is
distinct from the long-lag peak-ratio mechanism because it uses only a local
same-phase anchor, not whole-season peaks.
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
            # --- parent_short: OLS trend blended with persistence ---
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            parent_short = last_value  # default fallback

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
                        parent_short = 0.5 * trend_pred + 0.5 * last_value
                    else:
                        parent_short = last_value
                except Exception:
                    parent_short = last_value
            else:
                parent_short = last_value

            # --- seasonal_pred: prior-year target scaled by same-phase ratio ---
            prior_target_date = target_end_date - pd.Timedelta(days=364)
            prior_current_date = last_date - pd.Timedelta(days=364)

            # Find nearest released row to prior_target_date within 7 days
            date_diffs_target = (df["date"] - prior_target_date).abs()
            min_diff_pos_target = int(date_diffs_target.values.argmin())
            min_diff_target = date_diffs_target.iloc[min_diff_pos_target]

            # Find nearest released row to prior_current_date within 7 days
            date_diffs_current = (df["date"] - prior_current_date).abs()
            min_diff_pos_current = int(date_diffs_current.values.argmin())
            min_diff_current = date_diffs_current.iloc[min_diff_pos_current]

            if min_diff_target <= pd.Timedelta(
                days=7
            ) and min_diff_current <= pd.Timedelta(days=7):
                prior_target_value = float(df["admissions"].iloc[min_diff_pos_target])
                prior_current_value = float(df["admissions"].iloc[min_diff_pos_current])

                if (
                    prior_current_value > 0
                    and np.isfinite(prior_current_value)
                    and np.isfinite(prior_target_value)
                ):
                    ratio = last_value / prior_current_value
                    ratio = max(0.5, min(2.0, ratio))
                    seasonal_pred = prior_target_value * ratio
                    seasonal_pred = max(0.0, seasonal_pred)

                    if not np.isfinite(seasonal_pred):
                        seasonal_pred = parent_short
                else:
                    seasonal_pred = parent_short
            else:
                seasonal_pred = parent_short

            # Final short-lag prediction: blend
            prediction = 0.5 * parent_short + 0.5 * seasonal_pred

            if not np.isfinite(prediction):
                prediction = parent_short
            if not np.isfinite(prediction):
                prediction = last_value

        else:
            # Long lag: unscaled prior-year value (unchanged from parent)
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                # Fallback: median of all admissions values
                prediction = float(np.median(df["admissions"].values.astype(float)))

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
