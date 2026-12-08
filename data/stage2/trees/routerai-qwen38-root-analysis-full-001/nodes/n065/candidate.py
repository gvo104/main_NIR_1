"""
Multi-year seasonal average with intensity scaling for long-lag forecasts.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: use persistence (last observed admissions value).
- If lag_days > 28 (long-lag branch):
  1. Compute seasonal_date = target_end_date - 364 days.
  2. S_52 = all observations within ±21 days of seasonal_date.
  3. S_104 = all observations within ±21 days of (seasonal_date - 364 days).
  4. seasonal_base = mean of all admissions in S_52 ∪ S_104.
     Fallback: if union is empty, use ±28-day nearest search, then month-mean, then overall mean.
  5. current_peak = max admissions among observations with date > seasonal_date.
  6. prior_peak = max admissions among observations with date in (seasonal_date - 364, seasonal_date].
  7. If both peaks exist and prior_peak > 0:
       intensity_ratio = clip(current_peak / prior_peak, 0.5, 2.0)
       prediction = seasonal_base * intensity_ratio
     Else: prediction = seasonal_base
  8. If seasonal_base is 0, prediction = 0.

Deviation from parent: Instead of using a single nearest observation as the seasonal anchor,
we average across all available years (S_52 ∪ S_104) to reduce variance in the base estimate.
This is particularly beneficial when one year's value is an outlier relative to the multi-year average.
For the 83-row histories (2022-10 to 2024-04), both S_52 and S_104 typically contain observations,
giving a 2-year average that is more stable than the parent's single-year anchor.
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
            # Long-lag branch: multi-year seasonal average with intensity scaling
            seasonal_date = target_end_date - pd.Timedelta(days=364)

            # S_52: observations within ±21 days of seasonal_date
            s52_mask = (df["date"] >= seasonal_date - pd.Timedelta(days=21)) & (
                df["date"] <= seasonal_date + pd.Timedelta(days=21)
            )
            s52 = df[s52_mask]

            # S_104: observations within ±21 days of (seasonal_date - 364 days)
            s104_center = seasonal_date - pd.Timedelta(days=364)
            s104_mask = (df["date"] >= s104_center - pd.Timedelta(days=21)) & (
                df["date"] <= s104_center + pd.Timedelta(days=21)
            )
            s104 = df[s104_mask]

            # Union of S_52 and S_104 (they cannot overlap since centers are 364 days apart)
            union_mask = s52_mask | s104_mask
            union_df = df[union_mask]

            if not union_df.empty:
                seasonal_base = float(union_df["admissions"].mean())
            else:
                # Fallback 1: ±28-day nearest search around seasonal_date
                date_diff = (df["date"] - seasonal_date).abs()
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    seasonal_base = float(closest["admissions"].iloc[0])
                else:
                    # Fallback 2: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        seasonal_base = float(df.loc[month_mask, "admissions"].mean())
                    else:
                        # Fallback 3: overall mean
                        seasonal_base = float(df["admissions"].mean())

            # If seasonal_base is 0, prediction is 0
            if seasonal_base == 0:
                prediction = 0.0
            else:
                # Current peak: max admissions among observations with date > seasonal_date
                current_mask = df["date"] > seasonal_date
                if current_mask.any():
                    current_peak = float(df.loc[current_mask, "admissions"].max())
                else:
                    current_peak = None

                # Prior peak: max admissions among observations in (seasonal_date - 364, seasonal_date]
                prior_start = seasonal_date - pd.Timedelta(days=364)
                prior_mask = (df["date"] > prior_start) & (df["date"] <= seasonal_date)
                if prior_mask.any():
                    prior_peak = float(df.loc[prior_mask, "admissions"].max())
                else:
                    prior_peak = None

                # Apply intensity ratio if both peaks are available and prior_peak > 0
                if (
                    current_peak is not None
                    and prior_peak is not None
                    and prior_peak > 0
                ):
                    intensity_ratio = current_peak / prior_peak
                    intensity_ratio = float(np.clip(intensity_ratio, 0.5, 2.0))
                    prediction = seasonal_base * intensity_ratio
                else:
                    # Fallback: use seasonal_base directly
                    prediction = seasonal_base

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
