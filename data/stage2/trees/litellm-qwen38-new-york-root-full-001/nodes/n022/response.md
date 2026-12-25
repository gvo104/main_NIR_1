

```python
"""
Multiplicative ETS forecast for weekly NY influenza admissions.

Mechanism:
  - If gap_days <= 28 (short-lag branch):
    a. If n >= 104 (at least 2 full 52-week seasons): fit statsmodels ETS with
       trend='add', seasonal='mul', seasonal_periods=52, damped_trend=True,
       initialization_method='mle'. A +1.0 offset is added to all observations
       to ensure strict positivity (required for multiplicative seasonality).
       Forecast steps = max(1, round(gap_days/7)). The offset is subtracted
       from the forecast.
    b. If n < 104 or ETS fails (exception or non-convergence or non-finite
       forecast): fall back to parent's mechanism (seasonal ratio + 6-point
       linear trend, 50/50 blend).
    c. Clamp: prediction = max(0, forecast).
  - If gap_days > 28 (long-lag branch): seasonal naive (value closest to
    target_end_date - 364 days).
  - Final clamp: max(0, prediction). Non-finite values fall back to last_val.

Deviation from plan: Added a +1.0 offset to all observations before fitting ETS
to handle zero values. Multiplicative seasonality in statsmodels ETS can produce
non-finite results or fail to converge when observations contain zeros (as seen
in the control input with a 0 on 2024-10-12). The offset is subtracted from the
forecast before clamping. This is a standard technique for ETS with multiplicative
seasonality when zeros are present in the data.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.exponential_smoothing import ETS


def parent_short_lag(df, target_end_date, last_date, last_val, gap_days):
    """Parent's short-lag mechanism: seasonal ratio + 6-point linear trend, 50/50 blend."""
    n = len(df)

    # Seasonal ratio component
    target_last_year = target_end_date - pd.Timedelta(days=364)
    diffs_seasonal = (df["date"] - target_last_year).abs()
    idx_seasonal = diffs_seasonal.idxmin()
    seasonal_val = float(df["admissions"].iloc[idx_seasonal])

    last_obs_last_year = last_date - pd.Timedelta(days=364)
    diffs_recent = (df["date"] - last_obs_last_year).abs()
    idx_recent = diffs_recent.idxmin()
    recent_last_year = float(df["admissions"].iloc[idx_recent])

    if recent_last_year > 0:
        ratio = last_val / recent_last_year
        seasonal_ratio_pred = seasonal_val * ratio
    else:
        seasonal_ratio_pred = last_val

    # Trend component
    if n >= 3:
        k = min(6, n)
        recent = df["admissions"].iloc[-k:].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = recent.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (recent - y_mean))

        if Sxx > 0:
            slope = Sxy / Sxx
            intercept = y_mean - slope * x_mean
            target_idx = (k - 1) + gap_days / 7.0
            trend_pred = intercept + slope * target_idx
        else:
            trend_pred = recent[-1]

        trend_pred = max(0.0, trend_pred)
        prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred
    else:
        prediction = seasonal_ratio_pred

    return prediction


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    n = len(df)

    gap_days = (target_end_date - last_date).days

    if gap_days <= 0:
        # Target is at or before last observation; use last value
        prediction = last_val
    elif gap_days <= 28:
        # Short-lag branch
        if n >= 104:
            # Try ETS with multiplicative seasonality
            try:
                offset = 1.0
                series = df["admissions"].values.astype(float) + offset

                model = ETS(
                    series,
                    trend='add',
                    seasonal='mul',
                    seasonal_periods=52,
                    damped_trend=True,
                    initialization_method='mle'
                )
                result = model.fit(disp=False)

                if result.converged:
                    steps = max(1, round(gap_days / 7.0))
                    forecast = result.forecast(steps)
                    prediction = float(forecast[-1]) - offset
                    if not np.isfinite(prediction):
                        prediction = parent_short_lag(
                            df, target_end_date, last_date, last_val, gap_days
                        )
                else:
                    prediction = parent_short_lag(
                        df, target_end_date, last_date, last_val, gap_days
                    )
            except Exception:
                prediction = parent_short_lag(
                    df, target_end_date, last_date, last_val, gap_days
                )
        else:
            # Not enough data for ETS, use parent's mechanism
            prediction = parent_short_lag(
                df, target_end_date, last_date, last_val, gap_days
            )
    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Final validation and clamping
    if not np.isfinite(prediction):
        prediction = last_val
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```