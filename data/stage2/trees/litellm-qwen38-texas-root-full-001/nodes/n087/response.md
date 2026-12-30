

```python
"""
YoY ratio-adjusted seasonal forecast for long-lag origins, with OLS trend blend for short-lag.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from 364 days (52 weeks) before
  target_end_date, with fallback to the closest row within ±7 days, then to the
  last observation.
- If target_lag_days <= 14 (short-lag origins): take the last min(6, n) rows,
  fit OLS linear regression of admissions on x = 0,1,...,k-1, predict at
  x = k + weeks_to_target, and blend 50/50 with seasonal naive.
- If target_lag_days > 14 (long-lag origins): apply a year-over-year ratio
  adjustment to the seasonal naive.
    (1) Identify season_A: rows from the first date in the most recent October
        month present in history through the last available row. If no October
        exists, use all rows.
    (2) For each row in season_A, find the row in the full history whose date
        is closest to (row_date - 364 days) within ±7 days.
    (3) Compute ratio_i = admissions_A / admissions_B for each valid pair
        (exclude pairs where admissions_B == 0).
    (4) median_ratio = median of all valid ratios. Fallback: if fewer than 3
        valid pairs, use median_ratio = 1.0.
    (5) prediction = seasonal_naive * median_ratio.

Applicability: During long-lag origins (>14 days), the raw seasonal naive ignores
systematic level shifts between seasons. The YoY ratio captures whether the
current season's level has shifted relative to the previous season, correcting
the seasonal anchor accordingly.

Control check: target_end_date=2024-11-16, last_obs=2024-04-27, lag=203 days.
seasonal_naive = 373 (from 2023-11-18).
One ratio pair: 2024-04-27 (150) vs 2023-04-29 (110) → ratio = 1.3636.
With multiple pairs showing ratios > 1, median_ratio > 1, so
adjusted_seasonal > 373. Expected: prediction > 373.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal_naive: value from 364 days before target_end_date
        target_364 = target_end_date - pd.Timedelta(days=364)

        # Try exact match first
        exact_mask = df["date"] == target_364
        if exact_mask.any():
            seasonal_naive = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Fallback: closest row within ±7 days
            diffs = (df["date"] - target_364).abs()
            within_7 = diffs <= pd.Timedelta(days=7)
            if within_7.any():
                idx = diffs[within_7].idxmin()
                seasonal_naive = float(df.loc[idx, "admissions"])
            else:
                # Fallback: last observation
                seasonal_naive = float(df.iloc[-1]["admissions"])

        # Branch based on lag
        if target_lag_days <= 14:
            # Short-lag: multi-week OLS trend + seasonal blend
            if n >= 2:
                k = min(6, n)
                recent = df.iloc[-k:]
                x = np.arange(k, dtype=np.float64)
                y = recent["admissions"].values.astype(np.float64)

                # Manual OLS: slope = Sxy / Sxx, intercept = mean_y - slope * mean_x
                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (y - y_mean))

                if Sxx > 0:
                    slope = Sxy / Sxx
                    intercept = y_mean - slope * x_mean
                else:
                    slope = 0.0
                    intercept = y_mean

                weeks_to_target = max(0.0, float(target_lag_days)) / 7.0
                x_pred = float(k) + weeks_to_target
                trend_estimate = intercept + slope * x_pred
            else:
                trend_estimate = last_obs

            # Clamp to nonnegative
            trend_estimate = max(0.0, trend_estimate)
            prediction = 0.5 * trend_estimate + 0.5 * seasonal_naive
        else:
            # Long-lag: ratio-adjusted seasonal naive
            # Step 1: Identify season_A - rows from the first date in the most
            #         recent October month through the last available row.
            oct_mask = df["date"].dt.month == 10
            if oct_mask.any():
                oct_dates = df.loc[oct_mask, "date"]
                most_recent_oct_year = oct_dates.dt.year.max()
                oct_in_that_year = oct_dates[oct_dates.dt.year == most_recent_oct_year]
                season_start = oct_in_that_year.min()
                season_A = df[df["date"] >= season_start].reset_index(drop=True)
            else:
                # No October in history, use all rows as season_A
                season_A = df.reset_index(drop=True)

            # Step 2: For each row in season_A, find the matching row in the
            #         full history within ±7 days of (row_date - 364 days).
            ratios = []
            for i in range(len(season_A)):
                row_date = season_A.iloc[i]["date"]
                row_admissions = float(season_A.iloc[i]["admissions"])
                target_date = row_date - pd.Timedelta(days=364)

                # Find closest row in full history within ±7 days
                diffs = (df["date"] - target_date).abs()
                within_7 = diffs <= pd.Timedelta(days=7)
                if within_7.any():
                    idx = diffs[within_7].idxmin()
                    b_admissions = float(df.loc[idx, "admissions"])
                    if b_admissions > 0:
                        ratios.append(row_admissions / b_admissions)

            # Step 3: Compute median ratio with fallback
            if len(ratios) >= 3:
                median_ratio = float(np.median(ratios))
            else:
                median_ratio = 1.0

            # Step 4: Adjusted seasonal forecast
            adjusted_seasonal = seasonal_naive * median_ratio
            prediction = adjusted_seasonal

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```