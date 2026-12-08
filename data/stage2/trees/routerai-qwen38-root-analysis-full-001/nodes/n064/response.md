```python
"""
Damped linear trend for short-lag origins with seasonal intensity scaling for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28 (short-lag branch):
  1. Let n = min(6, len(df)). Extract the last n (date, admissions) pairs.
  2. If n >= 3: fit OLS linear regression y = a + b*t where t = 0, 1, ..., n-1.
     Compute trend_forecast = y_last + 0.7 * b (damped one-step projection).
     Compute persistence = y_last.
     Final prediction = max(0, 0.6 * persistence + 0.4 * trend_forecast).
  3. If n < 3: fall back to persistence (last observed value).
  4. If the linear slope is NaN or infinite, use persistence.
- If lag_days > 28 (long-lag branch):
  1. Find seasonal_naive_value: nearest observation to target_end_date - 364 days
     within ±28 days (with ±14 day priority).
  2. Find current_peak: max admissions among observations strictly after
     (target_end_date - 364 days). This captures the most recent flu season's peak.
  3. Find prior_peak: max admissions among observations in the window
     (target_end_date - 728 days, target_end_date - 364 days]. This captures
     the prior season's peak.
  4. If both peaks found and prior_peak > 0:
       intensity_ratio = current_peak / prior_peak, clipped to [0.5, 2.0]
       prediction = seasonal_naive_value * intensity_ratio
  5. Fallbacks: if either peak is not found or prior_peak == 0, use
     seasonal_naive_value directly.

Rationale: During the rising phase of flu season (common among short-lag
validation origins), pure persistence under-predicts because it discards the
upward momentum visible in recent observations. The damped linear trend
(damping factor 0.7) captures this momentum while preventing over-extrapolation
during peak or declining phases. The 0.6/0.4 blend between persistence and trend
provides a conservative adjustment.

Applicability: For short-lag origins (lag <= 28 days), the damped trend
adjusts for recent momentum. For long-lag origins (lag > 28 days), the
seasonal intensity ratio corrects for year-over-year flu season strength
differences.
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
            # Short-lag branch: damped linear trend
            n = min(6, len(df))
            if n >= 3:
                # Extract last n observations
                recent = df.tail(n).reset_index(drop=True)
                y = recent["admissions"].values.astype(float)
                t = np.arange(n, dtype=float)

                # OLS: y = a + b*t
                t_mean = t.mean()
                y_mean = y.mean()
                ss_tt = np.sum((t - t_mean) ** 2)

                if ss_tt > 0:
                    b = np.sum((t - t_mean) * (y - y_mean)) / ss_tt
                else:
                    b = 0.0

                # Check for NaN or infinite slope
                if np.isfinite(b):
                    trend_forecast = y[-1] + 0.7 * b
                    persistence = y[-1]
                    prediction = max(0.0, 0.6 * persistence + 0.4 * trend_forecast)
                else:
                    # Fallback to persistence if slope is invalid
                    prediction = last_obs_value
            else:
                # Fewer than 3 observations: use persistence
                prediction = last_obs_value
        else:
            # Long-lag branch: seasonal naive + intensity scaling
            # Find observation closest to target_end_date - 364 days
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
                seasonal_naive_value = float(closest["admissions"].iloc[0])
            else:
                # Try ±28 days
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    seasonal_naive_value = float(closest["admissions"].iloc[0])
                else:
                    # Fallback: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        seasonal_naive_value = float(
                            df.loc[month_mask, "admissions"].mean()
                        )
                    else:
                        # Overall mean
                        seasonal_naive_value = float(df["admissions"].mean())

            # Now apply intensity scaling
            # Current peak: max admissions among observations after seasonal_date
            current_mask = df["date"] > seasonal_date
            if current_mask.any():
                current_peak = float(df.loc[current_mask, "admissions"].max())
            else:
                current_peak = None

            # Prior peak: max admissions among observations in
            # (seasonal_date - 364, seasonal_date]
            prior_start = seasonal_date - pd.Timedelta(days=364)
            prior_mask = (df["date"] > prior_start) & (df["date"] <= seasonal_date)
            if prior_mask.any():
                prior_peak = float(df.loc[prior_mask, "admissions"].max())
            else:
                prior_peak = None

            # Apply intensity ratio if both peaks are available
            if current_peak is not None and prior_peak is not None and prior_peak > 0:
                intensity_ratio = current_peak / prior_peak
                intensity_ratio = np.clip(intensity_ratio, 0.5, 2.0)
                prediction = seasonal_naive_value * intensity_ratio
            else:
                # Fallback: use seasonal naive directly
                prediction = seasonal_naive_value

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