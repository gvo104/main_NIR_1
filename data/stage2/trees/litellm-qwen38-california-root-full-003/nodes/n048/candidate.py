"""
Damped 4-week OLS trend for short-lag origins with seasonal fallback.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag):
  - If at least 4 valid recent observations: take the last 4 dates/values;
    set x = (date - first_date).days / 7.0; compute OLS slope.
    If abs(slope) > 10: prediction = last_value + 0.6 * slope (damped trend).
    Otherwise: prediction = last_value (persistence).
  - If fewer than 4 valid observations: fall back to parent's two-difference rule
    for 3 observations, mean for 1-2, 0 for none.
- If target_lag_days > 28 (long-lag): seasonal-naive logic (find row closest to
  target_end_date - 364 days; if within 14 days use it, else mean of nearest rows
  on either side; if fewer than 53 rows use day-of-year matching).

Applicability: The damped OLS slope over 4 weekly observations captures sustained
momentum that the parent's two-difference rule discards when there is one noisy
reversal. The 0.6 damping factor limits overshoot. For long-lag origins, seasonal
alignment remains the best strategy.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date and finite admissions
    df = df[df["date"] <= issue_date].reset_index(drop=True)
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag between last observation and target
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch
            valid_vals = df["admissions"].values
            valid_dates = df["date"].values

            if len(valid_vals) >= 4:
                # Take last 4 observations
                last4_dates = valid_dates[-4:]
                last4_vals = valid_vals[-4:].astype(float)

                first_date = pd.Timestamp(last4_dates[0])
                x = np.array(
                    [(pd.Timestamp(d) - first_date).days / 7.0 for d in last4_dates]
                )
                y = last4_vals

                # Compute OLS slope
                x_mean = x.mean()
                y_mean = y.mean()
                ss_xx = np.sum((x - x_mean) ** 2)

                if ss_xx > 0:
                    slope = np.sum((x - x_mean) * (y - y_mean)) / ss_xx
                else:
                    slope = 0.0

                if abs(slope) > 10:
                    prediction = float(y[-1] + 0.6 * slope)
                else:
                    prediction = float(y[-1])
            elif len(valid_vals) >= 3:
                # Parent's two-difference rule for 3 observations
                obs = valid_vals[-3:].astype(float)
                d1 = obs[-2] - obs[-3]
                d2 = obs[-1] - obs[-2]

                if np.sign(d1) == np.sign(d2) and abs(d1) > 10 and abs(d2) > 10:
                    prediction = float(obs[-1] + d2)
                else:
                    prediction = float(obs[-1])
            elif len(valid_vals) >= 1:
                prediction = float(valid_vals.mean())
            else:
                prediction = 0.0
        else:
            # Long-lag branch: seasonal naive (52 weeks ago)
            target_minus_52w = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Main path: find the row closest to target_minus_52w
                date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
                closest_idx = date_diff_days.idxmin()
                closest_diff = int(date_diff_days.loc[closest_idx])

                if closest_diff <= 14:
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No row within ±14 days: use mean of nearest rows on either side
                    before = df[df["date"] < target_minus_52w]
                    after = df[df["date"] > target_minus_52w]

                    if len(before) > 0 and len(after) > 0:
                        val_before = float(before.iloc[-1]["admissions"])
                        val_after = float(after.iloc[0]["admissions"])
                        prediction = (val_before + val_after) / 2.0
                    elif len(before) > 0:
                        prediction = float(before.iloc[-1]["admissions"])
                    elif len(after) > 0:
                        prediction = float(after.iloc[0]["admissions"])
                    else:
                        prediction = float(df["admissions"].mean())
            else:
                # Fallback for short history: day-of-year matching with wrap-around
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 10
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
