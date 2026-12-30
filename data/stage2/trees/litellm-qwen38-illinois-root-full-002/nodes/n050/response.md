

```python
"""
Blend damped trend with seasonal naive for active-season short-lag origins,
and multi-year seasonal average for long-lag origins in weekly Illinois
influenza hospital admissions forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28 (short-lag):
    (1) Compute damped trend forecast: take last min(6, n) observations,
        fit linear regression on week index, extrapolate with 0.85 damping
        over steps_ahead = lag/7 weeks. If n < 3, use persistence.
    (2) Compute seasonal_naive: find the observation in history whose date
        is closest to (target_end_date - 365 days). If found within 21 days,
        use its value; otherwise set seasonal_naive = None.
    (3) If last_observation_value > 20 AND seasonal_naive is not None:
        prediction = 0.5 * trend_forecast + 0.5 * seasonal_naive.
    (4) Else: prediction = trend_forecast (or persistence if n < 3).
  - If target_lag_days > 28 (long-lag): multi-year seasonal average.
    For k in {1, 2, 3}: compute anchor = target_end_date - k*365 days.
    Find all observations within ±14 days of each anchor and collect their
    values. Prediction = mean of all collected values across all years.
    Fallback: median of observations in same calendar month ±1.
  - If history is empty: prediction = 0.

Applicability:
  - Short-lag origins during active flu season (recent level > 20): the
    damped trend alone underestimates because it extrapolates a linear
    slope that lags behind the seasonal peak. Blending with the one-year-ago
    observation at 50/50 captures both the current trajectory and the
    expected seasonal magnitude.
  - Short-lag origins outside active season (level <= 20): pure damped
    trend is appropriate as there is no strong seasonal signal to blend.
  - Long-lag origins (>28 days): multi-year seasonal average leverages
    annual periodicity with reduced variance.

Deviation note:
  - The 0.85 damping factor prevents over-extrapolation when the trend is
    steep or noisy.
  - The seasonal_naive uses the single closest observation to the
    one-year-ago date (not a window average), which is more responsive
    to the actual seasonal level at that specific time.
  - The threshold of 20 admissions distinguishes active flu season from
    background/interseasonal levels.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # --- Short-lag: damped trend + optional seasonal naive blend ---

            # (1) Damped trend forecast
            if n_rows < 3:
                trend_forecast = last_obs_value
            else:
                window_size = min(6, n_rows)
                recent = df.iloc[-window_size:].reset_index(drop=True)
                y = recent["admissions"].values.astype(float)
                x = np.arange(window_size, dtype=float)

                # Fit linear regression: y = intercept + slope * x
                slope, intercept = np.polyfit(x, y, 1)

                # steps_ahead in weeks
                steps_ahead = (target_end_date - last_obs_date).days / 7.0

                # Damped trend extrapolation
                trend_forecast = y[-1] + 0.85 * slope * steps_ahead
                trend_forecast = max(0.0, trend_forecast)

            # (2) Seasonal naive: closest observation to target_end_date - 365 days
            seasonal_anchor = target_end_date - pd.Timedelta(days=365)
            date_diffs = (df["date"] - seasonal_anchor).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff_days = date_diffs.loc[min_diff_idx].days

            if min_diff_days <= 21:
                seasonal_naive = float(df.loc[min_diff_idx, "admissions"])
            else:
                seasonal_naive = None

            # (3) Blend if active season and seasonal naive available
            if last_obs_value > 20 and seasonal_naive is not None:
                prediction = 0.5 * trend_forecast + 0.5 * seasonal_naive
            else:
                # (4) Use trend forecast (or persistence already handled)
                prediction = trend_forecast

        else:
            # --- Long-lag: multi-year seasonal average ---
            collected_values = []
            for k in range(1, 4):  # k = 1, 2, 3 years back
                anchor = target_end_date - pd.Timedelta(days=k * 365)
                date_diffs = (df["date"] - anchor).abs()
                mask = date_diffs <= pd.Timedelta(days=14)
                if mask.sum() > 0:
                    collected_values.extend(df.loc[mask, "admissions"].tolist())

            if len(collected_values) > 0:
                prediction = float(np.mean(collected_values))
            else:
                # Fallback: median of observations in same calendar month ±1
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```