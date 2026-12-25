

```python
#!/usr/bin/env python3
"""
Bounded Seasonal Carry-Over Long-Lag Scaling for Weekly California
Influenza Hospital Admissions.

Mechanism:
- Short-lag (gap <= 28 days, n >= 3): Blend 50/50 of damped linear trend
  and seasonal ratio (unchanged from parent).
- Long-lag (gap > 28 days):
  1. Compute base_forecast using windowed multi-point seasonal analogue
     (distance-weighted average within 21 days of target_end_date-364,
     optionally blended 0.7/0.3 with target_end_date-728).
  2. Compute a bounded year-over-year scaling factor:
     - Find the observation closest to last_date - 364 days (within 14 days).
     - If last_obs > 5 and last_obs_analogue > 5, compute raw_ratio = last_obs / last_obs_analogue.
     - Otherwise raw_ratio = 1.
     - Clip raw_ratio to [0.5, 2.0].
     - scale = 1 + 0.4 * (clipped_ratio - 1).
  3. final_forecast = base_forecast * scale.
  4. If base_forecast is missing or nonfinite, fall back to mean of last min(4, n) observations.
     If n == 0, use 0.

Rationale: The parent's long-lag analogue assumes the current year follows
the previous year. The last released observation and its prior-year analogue
can indicate a year-over-year level shift. A bounded multiplier reduces bias
when the current year is atypical and remains near no-op when the ratio is
close to 1. In the fixed long_lag check case, 151/26 is clipped to 2.0 giving
scale=1.4, so prediction = 1.4 * parent long-lag base.

Uses 364-day shifts to preserve the Saturday cycle. All operations are
deterministic and use only released rows.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=14):
    """Find the observation closest to target_date within max_days.
    Returns the admissions value or None if not found."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[idx])
    return None


def windowed_analogue(df, target_analogue_date, window_days=21):
    """Compute inverse-distance-weighted average of observations within
    window_days of target_analogue_date.
    weight_i = 1 / (1 + |date_i - target_analogue_date| in days)
    Returns None if no observations found in the window."""
    if len(df) == 0:
        return None
    mask = (df["date"] - target_analogue_date).abs() <= pd.Timedelta(days=window_days)
    subset = df[mask]
    if len(subset) == 0:
        return None
    distances = (
        subset["date"] - target_analogue_date
    ).abs().dt.total_seconds() / 86400.0
    weights = 1.0 / (1.0 + distances)
    values = subset["admissions"].values.astype(float)
    return float(np.sum(weights * values) / np.sum(weights))


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    n = len(df)

    if n == 0:
        prediction = {"prediction": 0.0}
        with open(output_path, "w") as f:
            json.dump(prediction, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 28 and n >= 3:
        # Short-lag: blend damped trend with seasonal ratio
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
        else:
            b = Sxy / Sxx

        y_last = y[-1]
        h = gap_days / 7.0
        phi = 0.7

        if phi == 1.0:
            damped_trend = y_last + b * h
        else:
            damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)
            damped_trend = y_last + b * damped_sum

        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        last_obs_analogue_date = last_date - pd.Timedelta(days=364)

        target_analogue = find_closest_obs(df, target_analogue_date, max_days=14)
        last_obs_analogue = find_closest_obs(df, last_obs_analogue_date, max_days=14)

        if (
            target_analogue is not None
            and last_obs_analogue is not None
            and last_obs_analogue > 0
        ):
            seasonal_forecast = y_last * (target_analogue / last_obs_analogue)
        else:
            seasonal_forecast = damped_trend

        forecast = 0.5 * damped_trend + 0.5 * seasonal_forecast
    else:
        # Long-lag: windowed multi-point seasonal analogue + bounded scaling
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        forecast_recent = windowed_analogue(df, target_analogue_date, window_days=21)

        target_analogue2_date = target_end_date - pd.Timedelta(days=728)
        forecast_older = windowed_analogue(df, target_analogue2_date, window_days=21)

        if forecast_recent is not None and forecast_older is not None:
            base_forecast = 0.7 * forecast_recent + 0.3 * forecast_older
        elif forecast_recent is not None:
            base_forecast = forecast_recent
        elif forecast_older is not None:
            base_forecast = forecast_older
        else:
            base_forecast = None

        # Compute bounded year-over-year scaling factor
        last_obs = float(df["admissions"].iloc[-1])
        last_obs_analogue_date = last_date - pd.Timedelta(days=364)
        last_obs_analogue = find_closest_obs(df, last_obs_analogue_date, max_days=14)

        if last_obs > 5 and last_obs_analogue is not None and last_obs_analogue > 5:
            raw_ratio = last_obs / last_obs_analogue
        else:
            raw_ratio = 1.0

        clipped_ratio = float(np.clip(raw_ratio, 0.5, 2.0))
        scale = 1.0 + 0.4 * (clipped_ratio - 1.0)

        if base_forecast is not None and np.isfinite(base_forecast):
            forecast = base_forecast * scale
        else:
            k = min(4, n)
            forecast = float(df["admissions"].iloc[-k:].mean())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```