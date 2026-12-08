```python
"""
Smoothed multi-week seasonal reference for long-lag origins.

Mechanism:
- For short-lag origins (lag_days <= 28): uses persistence (last observation),
  which is most relevant when the last data point is from the same season.
- For long-lag origins (lag_days > 28): instead of using a single point at the
  52-week-prior date, averages all observations within ±14 days of the seasonal
  date. This pools 3-4 weekly readings to reduce variance while preserving the
  seasonal level signal.

Rationale: A single observation at the exact 52-week-prior date is a noisy
estimate of the seasonal level. Averaging nearby weeks smooths week-to-week
noise in flu admissions while maintaining the seasonal anchor. This is most
impactful for long-lag origins where the seasonal value is the sole forecast
signal.

Fallback hierarchy for long-lag:
1. Mean of observations within ±14 days of seasonal_date
2. Mean of observations within ±28 days of seasonal_date
3. Mean of observations in same month ± 1 month as target_end_date (any year)
4. Overall mean of all admissions
5. 0 if history is empty

Applicability: Best when the seasonal pattern is stable year-over-year and
week-to-week noise is significant relative to seasonal level changes.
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
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: smoothed seasonal reference
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            # Step 1: Mean within ±14 days
            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                prediction = float(df.loc[within_14, "admissions"].mean())
            else:
                # Step 2: Mean within ±28 days
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    prediction = float(df.loc[within_28, "admissions"].mean())
                else:
                    # Step 3: Mean of same month ± 1 month (any year)
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        prediction = float(df.loc[month_mask, "admissions"].mean())
                    else:
                        # Step 4: Overall mean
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
```