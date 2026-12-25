

```python
"""
Lag-conditional forecasting for weekly California influenza hospital admissions.

Mechanism:
- For short-lag origins (target_lag_days <= 14) with sufficient history (n >= 104):
  Fit ExponentialSmoothing (additive damped trend, additive 52-week seasonal,
  estimated initialization). Forecast target_lag_weeks steps ahead and take
  the last value. If HW fails, fall back to seasonal naive anchor or mean.
- For long-lag origins (target_lag_days > 14) or insufficient history (n < 104):
  Use a seasonal uplift approach:
    1. recent_level = median of last up to 6 observations.
    2. For each history date w within 21 days of (target_end_date - 364d),
       find the closest history date c to (w - target_lag_days) within 21 days.
       If found, record uplift = y[w] - y[c].
    3. U = median of all uplifts found.
    4. prediction = recent_level + U (if U is finite).
    5. Fallback: seasonal naive anchor A (closest to target_end_date - 364d
       within 21 days), then overall mean.

Rationale:
During long-lag origins (e.g., data ends in April but target is in November),
the bare seasonal naive (last year's November value) ignores the current
season's intensity. By computing the historical uplift from the anchor week
to the target season and applying it to the recent level, the forecast
adapts to whether the current season is stronger or weaker than last year.

Deviation from parent: The parent used bare seasonal naive for all long-lag
origins. This version replaces that with a recent-level-plus-uplift forecast
that accounts for current-season trajectory relative to the prior year.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    # Edge case: no data
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days
    target_lag_weeks = max(1, round(target_lag_days / 7))

    # Compute seasonal naive anchor A: closest value to target_end_date - 364d within 21d
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs = np.abs((dates - target_minus_52w).days).values
    idx_a = int(np.argmin(date_diffs))
    A = float(y[idx_a]) if date_diffs[idx_a] <= 21 else None

    prediction = None

    if target_lag_days <= 14 and n >= 104:
        # Short-lag with sufficient history: use HW
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fitted = model.fit()
            forecast = fitted.forecast(target_lag_weeks)
            prediction = float(forecast[-1])
        except Exception:
            prediction = None

        # If HW failed, fall back to A or mean
        if prediction is None or not np.isfinite(prediction):
            if A is not None:
                prediction = A
            else:
                prediction = float(np.mean(y))
    else:
        # Long-lag or insufficient history: seasonal uplift from recent level
        # recent_level = median of last up to 6 observations
        recent_level = float(np.median(y[-6:]))

        # Build uplifts: for each history date w within 21d of (target_end_date - 364d),
        # find c closest to (w - target_lag_days) within 21d; if found, append y[w] - y[c]
        uplifts = []
        for i in range(n):
            w = dates[i]
            if abs((w - target_minus_52w).days) <= 21:
                target_c = w - pd.Timedelta(days=target_lag_days)
                diffs_c = np.abs((dates - target_c).days).values
                idx_c = int(np.argmin(diffs_c))
                if diffs_c[idx_c] <= 21:
                    uplifts.append(y[i] - y[idx_c])

        U = float(np.median(uplifts)) if len(uplifts) > 0 else None

        if U is not None and np.isfinite(U):
            prediction = recent_level + U
        elif A is not None:
            prediction = A
        else:
            prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```