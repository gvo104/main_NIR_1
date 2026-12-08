"""
Lag-aware hybrid: persistence for short-lag, seasonal naive for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: use persistence (last observed admissions value).
  This captures current level and momentum for origins where recent data
  is available.
- If lag_days > 28: use seasonal naive (observation closest to
  target_end_date - 364 days within ±28 days). This anchors to the
  correct seasonal level when the last observation is from a different
  flu season.

Fallback hierarchy for the seasonal branch:
1. Nearest observation within ±14 days of seasonal date
2. Nearest observation within ±28 days of seasonal date
3. Mean of observations in same calendar month ± 1 month as target_end_date
4. Overall mean of all admissions
5. If history is empty, prediction = 0

Applicability: For origins where the last observation is within 28 days
of target_end_date (28 of 35 validation origins), persistence captures
the current level and momentum far better than a 52-week-prior value.
For origins where the last observation is 161+ days prior (7 of 35 origins),
the 52-week-prior value anchors to the correct seasonal level.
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

    # Handle empty history
    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Persistence: use last observed value
            prediction = last_obs_value
        else:
            # Seasonal naive: find observation closest to target_end_date - 364 days
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            # Try ±14 days first
            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                candidates = df[within_14]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                prediction = float(closest["admissions"].iloc[0])
            else:
                # Try ±28 days
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    prediction = float(closest["admissions"].iloc[0])
                else:
                    # Fallback: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        prediction = float(df.loc[month_mask, "admissions"].mean())
                    else:
                        # Overall mean
                        prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
