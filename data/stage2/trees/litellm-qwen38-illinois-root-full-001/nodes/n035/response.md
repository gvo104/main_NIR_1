

```python
"""
Multi-Week YoY Ratio Seasonal Naive for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate.
  - Compute target_last_year = target_end_date - 364 days.
  - Find ly_target: the admissions value in history closest to target_last_year (within +/-7 days).
  - For the last min(4, n_obs) observations in history, compute for each:
    - ly_date = obs_date - 364 days
    - Find closest history value within +/-7 days
    - If found and > 0, compute ratio = obs_value / ly_value
  - Compute scale = mean of all valid ratios. If no valid ratios, scale = 1.0.
  - forecast = ly_target * scale.
  - Clamp to max(0, forecast).
  - Fallback: if ly_target is not found (no row within 7 days of target_last_year),
    use Holt-Winters additive seasonal (period=52) if n_obs>=105, else damped trend.

Applicability:
  - Averaging the YoY ratio over multiple weeks reduces variance compared to the single-point
    ratio used by the parent. This is particularly beneficial when the most recent week's
    ratio is an outlier due to weekly noise or the tail of a seasonal decline.
  - For long-lag origins, the multi-week ratio better represents the overall seasonal intensity
    shift between years rather than just the instantaneous ratio at the tail.
  - For short-lag origins, it smooths out weekly noise in the ratio.

Deviation from planner:
  - None material. The implementation follows the planner's instructions directly.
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


def holt_winters_fallback(history, target_end_date):
    """Holt-Winters fallback when seasonal naive is unavailable."""
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)
    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        return float(y[-1])

    if n_obs >= 105:
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
    else:
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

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

    # Compute target_last_year = target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)

    # Find ly_target: value from last year near the target date
    ly_target = find_closest_value(history, target_last_year, tolerance_days=7)

    if ly_target is None:
        # Fallback: history too short to cover last year's target date
        forecast = holt_winters_fallback(history, target_end_date)
    else:
        # Multi-week YoY ratio: use last min(4, n_obs) observations
        n_ratio_weeks = min(4, n_obs)
        recent = history.iloc[-n_ratio_weeks:]

        ratios = []
        for _, row in recent.iterrows():
            obs_date = row["date"]
            obs_value = float(row["admissions"])
            ly_date = obs_date - pd.Timedelta(days=364)
            ly_value = find_closest_value(history, ly_date, tolerance_days=7)
            if ly_value is not None and ly_value > 0:
                ratios.append(obs_value / ly_value)

        if ratios:
            scale = float(np.mean(ratios))
        else:
            scale = 1.0

        forecast = ly_target * scale

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```