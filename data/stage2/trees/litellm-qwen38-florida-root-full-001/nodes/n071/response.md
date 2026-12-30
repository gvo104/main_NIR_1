

```python
"""
Trend-Adjusted Seasonal Ratio for weekly Florida influenza hospital admissions.

Mechanism:
- For short-lag origins (gap <= 60 days) with sufficient history (n_obs >= 104):
  Use multiplicative Holt-Winters (reused from parent) for stability, falling
  back to trend-adjusted seasonal ratio if HW fails.
- For all other cases (long-lag or insufficient history):
  Use trend-adjusted seasonal ratio:
  1. Estimate linear trend from last min(12, n_obs) observations via OLS.
  2. Project trend with exponential damping (phi=0.85):
     trend_projected = last_value + slope * sum(phi^i, i=1..h)
  3. Compute seasonal ratio from calendar-aligned rows one year prior:
     ratio = value_at(target - 364d) / value_at(last_date - 364d)
  4. prediction = max(0, trend_projected) * ratio

Applicability: The trend component captures epidemic phase (rising/falling),
while the seasonal ratio captures the annual amplification pattern. This is
particularly useful for long-lag origins where the parent's raw annual
analogue fails to account for the changing epidemic trajectory.

Deviation from direction: Added exponential damping (phi=0.85) to the trend
projection to prevent over-extrapolation over long horizons. Without damping,
a linear slope projected 29 weeks ahead can produce extreme values (zero or
very large) that degrade MAE. Damping is standard in exponential smoothing
literature and ensures the trend contribution remains bounded.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest(df, target_date, max_diff_days=14):
    """Find the row index in df whose date is closest to target_date within max_diff_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_diff_days:
        return idx
    return None


def compute_trend_adjusted_ratio(df, last_date, last_value, target_end_date, n_obs):
    """Compute trend-adjusted seasonal ratio prediction."""
    # Step 2: Compute gap and h
    gap = (target_end_date - last_date).days
    h = max(1, int(round(gap / 7)))

    # Step 3: Estimate trend from last min(12, n_obs) observations
    window = min(12, n_obs)
    recent = df.iloc[-window:]
    x = np.arange(window, dtype=float)
    y = recent["admissions"].values.astype(float)

    # OLS linear regression: y = intercept + slope * x
    if window >= 2:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        slope = 0.0

    # Step 4: trend_projected with exponential damping
    phi = 0.85
    damping_sum = sum(phi ** i for i in range(1, h + 1))
    trend_projected = last_value + slope * damping_sum
    trend_projected = max(0.0, trend_projected)

    # Step 5: Seasonal ratio from calendar-aligned rows one year prior
    row_a_target = last_date - pd.Timedelta(days=364)
    row_b_target = target_end_date - pd.Timedelta(days=364)

    idx_a = find_closest(df, row_a_target, max_diff_days=14)
    idx_b = find_closest(df, row_b_target, max_diff_days=14)

    if idx_a is not None and idx_b is not None:
        val_a = float(df.iloc[idx_a]["admissions"])
        val_b = float(df.iloc[idx_b]["admissions"])
        if val_a > 0:
            ratio = val_b / val_a
        else:
            ratio = 1.0
    else:
        ratio = 1.0

    # Step 6: prediction
    prediction = trend_projected * ratio
    return prediction


def try_hw(series, trend, seasonal, h):
    """Try fitting HW and return forecast at step h, or None on failure."""
    try:
        model = ExponentialSmoothing(
            series,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=52,
            initialization_method="estimated",
        )
        fitted = model.fit()
        fcst_array = fitted.forecast(h)
        prediction = float(fcst_array[-1])
        if np.isfinite(prediction) and prediction > 0:
            return prediction
    except Exception:
        pass
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])
    n_obs = len(df)

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    # Fallback for very short history
    if n_obs < 4:
        prediction = last_value
    else:
        # For short-lag with enough data, try HW first (reuse parent's strength)
        if gap <= 60 and n_obs >= 104:
            h = max(1, int(round(gap / 7)))
            series = df["admissions"].values.astype(float)
            prediction = None

            # Try multiplicative HW (requires strictly positive data)
            if np.all(series > 0):
                prediction = try_hw(series, "mul", "mul", h)

            # Fall back to additive HW if multiplicative failed
            if prediction is None:
                prediction = try_hw(series, "add", "add", h)

            # Fall back to trend-adjusted seasonal ratio
            if prediction is None:
                prediction = compute_trend_adjusted_ratio(
                    df, last_date, last_value, target_end_date, n_obs
                )
        else:
            # Long-lag or insufficient history: use trend-adjusted seasonal ratio
            prediction = compute_trend_adjusted_ratio(
                df, last_date, last_value, target_end_date, n_obs
            )

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```