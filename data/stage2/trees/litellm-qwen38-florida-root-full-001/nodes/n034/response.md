

```python
"""
Multiplicative Holt-Winters seasonal exponential smoothing for weekly Florida
influenza hospital admissions forecasting.

Mechanism:
- If gap <= 60 days AND n_obs >= 104 (2 full seasonal cycles):
  - Fit statsmodels ExponentialSmoothing with trend='mul', seasonal='mul',
    seasonal_periods=52, initialization_method='estimated'.
  - Compute h = max(1, round(gap / 7)) as the number of weekly steps ahead.
  - prediction = fitted.forecast(h)[-1].
  - If prediction is not finite or <= 0, fall back to additive HW.
  - If additive HW also fails, fall back to seasonal ratio.
- If gap <= 60 days AND n_obs < 104: use seasonal ratio directly.
- If gap > 60 days: use raw annual analogue.
- Clamp: prediction = max(0.0, prediction).

Applicability: Multiplicative seasonality is more appropriate for influenza
admissions where peak amplitude scales with the overall level. The seasonal
amplitude grows with the level, which is characteristic of multiplicative
seasonality. This should better capture the seasonal amplification toward
the November peak compared to additive HW.

Deviation: Added a check for zero/negative values before attempting
multiplicative HW (which requires strictly positive data). If zeros are
present, we skip directly to additive HW.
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


def seasonal_ratio_fallback(df, last_date, last_value, target_end_date):
    """Seasonal ratio logic: last_value * row_b / row_a where
    row_a is closest to last_date - 364 and row_b is closest to target_end_date - 364."""
    row_a_target = last_date - pd.Timedelta(days=364)
    row_b_target = target_end_date - pd.Timedelta(days=364)

    idx_a = find_closest(df, row_a_target, max_diff_days=14)
    idx_b = find_closest(df, row_b_target, max_diff_days=14)

    if idx_a is not None and idx_b is not None:
        row_a_value = float(df.iloc[idx_a]["admissions"])
        row_b_value = float(df.iloc[idx_b]["admissions"])
        if row_a_value > 0:
            ratio = row_b_value / row_a_value
            return last_value * ratio
        else:
            return last_value
    else:
        return last_value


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

    if gap <= 60:
        # Short lag: try multiplicative HW first, then additive HW, then seasonal ratio
        prediction = None

        if n_obs >= 104:
            h = max(1, int(round(gap / 7)))
            series = df["admissions"].values.astype(float)

            # Try multiplicative HW (requires strictly positive data)
            if np.all(series > 0):
                prediction = try_hw(series, "mul", "mul", h)

            # Fall back to additive HW if multiplicative failed
            if prediction is None:
                prediction = try_hw(series, "add", "add", h)

        # Fall back to seasonal ratio if HW didn't produce a valid result
        if prediction is None:
            prediction = seasonal_ratio_fallback(
                df, last_date, last_value, target_end_date
            )
    else:
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        idx = find_closest(df, analogue_target, max_diff_days=14)

        if idx is not None:
            prediction = float(df.iloc[idx]["admissions"])
        else:
            prediction = float(np.median(df["admissions"].values))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```