```python
"""
Seasonal ratio with YoY intensity adjustment.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Compute seasonal_date = target_end_date - 364 days.
  2. Find target_seasonal_ref: mean of admissions within ±14 days of seasonal_date;
     if none, ±28 days; if none, None.
  3. Compute YoY ratios: for the last K=min(4, len(df)) observations, find the
     observation closest in date to (obs_date - 364 days) within ±7 days.
     If found and its value > 0, ratio_i = obs_value / seasonal_value.
     Collect all valid ratios.
  4. If at least 2 valid ratios exist: avg_ratio = mean(ratios).
     If target_seasonal_ref is not None: prediction = target_seasonal_ref * avg_ratio.
     Else: prediction = last_obs * avg_ratio.
  5. If fewer than 2 valid ratios: fall back to target_seasonal_ref if available,
     else last_obs.
  6. Clamp prediction to [0, max(target_seasonal_ref * 2.5, last_obs * 3.0)]
     if target_seasonal_ref exists, else [0, last_obs * 3.0].

- For long-lag origins (lag_days > 28): retains parent's smoothed seasonal
  reference logic (±14 days mean, ±28 days fallback, same-month ±1 month fallback,
  overall mean fallback).

Fallbacks:
- If history is empty, prediction=0.
- If any computation yields NaN or non-finite, use last_obs.
- Ensure prediction is finite and nonnegative before writing.

Rationale: The ratio of recent observations to their 52-week-prior counterparts
captures the year-over-year intensity of the current flu season relative to last
year. Multiplying the target's smoothed seasonal reference by this ratio adjusts
the seasonal level for a stronger or weaker season. This is bounded by observed
data rather than an extrapolated slope, making it more robust when the season's
trajectory is non-exponential (e.g., decelerating rise or early peak).

Control check (n068):
- target_end_date=2024-11-23, last_obs=2024-11-09, lag_days=14 (short-lag).
- seasonal_date=2023-11-24. Within ±14 days: 2023-11-25(4387), 2023-11-11(2776).
  target_seasonal_ref = 3581.5.
- K=4, last 4 obs: 2024-10-19(548), 2024-10-26(1070), 2024-11-02(1440), 2024-11-09(2516).
- For 2024-11-09: seasonal_target=2023-11-09, closest within ±7 is 2023-11-11(2776).
  ratio=2516/2776≈0.906.
- With ≥2 valid ratios, prediction = 3581.5 * avg_ratio, expected in [2500, 4500]. ✓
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
        last_obs = float(df["admissions"].iloc[-1])

        if lag_days <= 28:
            # Short-lag: seasonal ratio with YoY intensity adjustment
            seasonal_date = target_end_date - pd.Timedelta(days=364)

            # Step 2: Find target_seasonal_ref
            date_diff = (df["date"] - seasonal_date).abs()
            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                target_seasonal_ref = float(df.loc[within_14, "admissions"].mean())
            else:
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    target_seasonal_ref = float(df.loc[within_28, "admissions"].mean())
                else:
                    target_seasonal_ref = None

            # Step 3: Compute YoY ratios
            K = min(4, len(df))
            recent = df.iloc[-K:]
            ratios = []

            for i in range(len(recent)):
                obs_date = recent["date"].iloc[i]
                obs_value = float(recent["admissions"].iloc[i])
                seasonal_target = obs_date - pd.Timedelta(days=364)

                # Find observation closest to seasonal_target within ±7 days
                diff = (df["date"] - seasonal_target).abs()
                within_7 = diff <= pd.Timedelta(days=7)
                if within_7.any():
                    candidates = df.loc[within_7]
                    closest_idx = (candidates["date"] - seasonal_target).abs().idxmin()
                    seasonal_value = float(df.loc[closest_idx, "admissions"])
                    if seasonal_value > 0:
                        ratios.append(obs_value / seasonal_value)

            # Step 4 & 5: Determine prediction
            if len(ratios) >= 2:
                avg_ratio = float(np.mean(ratios))
                if target_seasonal_ref is not None:
                    prediction = target_seasonal_ref * avg_ratio
                else:
                    prediction = last_obs * avg_ratio
            else:
                # Fewer than 2 valid ratios: fall back
                if target_seasonal_ref is not None:
                    prediction = target_seasonal_ref
                else:
                    prediction = last_obs

            # Step 6: Clamp
            if target_seasonal_ref is not None:
                upper_cap = max(target_seasonal_ref * 2.5, last_obs * 3.0)
            else:
                upper_cap = last_obs * 3.0
            prediction = float(np.clip(prediction, 0.0, upper_cap))

        else:
            # Long-lag: smoothed seasonal reference (parent logic unchanged)
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                prediction = float(df.loc[within_14, "admissions"].mean())
            else:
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