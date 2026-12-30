

```python
"""
Latest Single YoY Ratio Seasonal Naive for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate. If empty, write 0.0.
  - Compute target_ly = target_end_date - 364 days.
  - Find anchor: the admissions value in history closest to target_ly within +/-7 days.
  - If anchor is None (history doesn't cover last year's target week):
    - Build a complete 7-day grid from first to last date, interpolate, ffill, clip at 0.
    - Fit ExponentialSmoothing(trend='add', damped_trend=True) and forecast horizon//7 steps.
    - If that fails, use last value or 0.
  - Otherwise, scan history from latest to earliest:
    - For each observation, compute ly_date = obs_date - 364 days.
    - Find nearest history value within +/-7 days.
    - If found and previous-year value > 0, set scale = obs_value / ly_value and stop.
  - If no valid ratio found, scale = 1.0.
  - forecast = anchor * scale.
  - Clamp to 0, replace nonfinite with 0.

Applicability:
  - Using the latest valid YoY ratio preserves the most current seasonal-intensity signal
    and avoids tail-decline averaging that the parent's 4-week mean introduces.
  - This is expected to perform better at long-lag origins (161-203 days) where the
    most recent observation captures the peak intensity ratio more accurately.

Deviation from planner:
  - None. Implementation follows the planner's instructions directly.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest_value(history, target_date, tolerance_days=7):
    """Find the admissions value in history closest to target_date within tolerance.

    Returns None if no row is within the tolerance window.
    """
    diffs = (history["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=tolerance_days):
        idx = diffs.idxmin()
        return float(history.loc[idx, "admissions"])
    return None


def damped_trend_fallback(history, target_end_date):
    """Damped trend fallback when seasonal naive is unavailable."""
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="7D")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()
    series = series.clip(lower=0)

    y = series.values.astype(float)
    n_obs = len(y)
    horizon_days = (target_end_date - last_date).days
    steps = max(1, horizon_days // 7)

    if steps <= 0:
        return float(y[-1])

    try:
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])
    except Exception:
        forecast = float(y[-1])

    return max(0.0, forecast)


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    n_obs = len(history)

    if n_obs == 0:
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute target_ly = target_end_date - 364 days
    target_ly = target_end_date - pd.Timedelta(days=364)

    # Find anchor: value from last year near the target date
    anchor = find_closest_value(history, target_ly, tolerance_days=7)

    if anchor is None:
        # Fallback: history too short to cover last year's target date
        forecast = damped_trend_fallback(history, target_end_date)
    else:
        # Scan history from latest to earliest for the first valid YoY ratio
        scale = 1.0
        for i in range(n_obs - 1, -1, -1):
            obs_date = history.loc[i, "date"]
            obs_value = float(history.loc[i, "admissions"])
            ly_date = obs_date - pd.Timedelta(days=364)
            ly_value = find_closest_value(history, ly_date, tolerance_days=7)
            if ly_value is not None and ly_value > 0:
                scale = obs_value / ly_value
                break

        forecast = anchor * scale

    # Clamp to nonnegative and handle nonfinite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```