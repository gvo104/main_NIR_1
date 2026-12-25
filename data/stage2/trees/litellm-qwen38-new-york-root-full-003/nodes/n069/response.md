

```python
#!/usr/bin/env python3
"""
Trend Extrapolation Short Lag for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days): Fit linear regression y = intercept + slope*x on the
  last min(4, n) observations with x = 0, 1, ..., k-1 (weeks). Extrapolate to
  x_target = (target_end_date - date_of_first_fitted_obs).days / 7.
  Forecast = intercept + slope * x_target, clipped to nonnegative.
  Fallback: if fewer than 3 observations available or forecast is non-finite, use last_obs.
- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.
- Long lag (> 60 days): Peak-Ratio Scaled Seasonal Analogue (same as parent).
  a. Define current season from most recent Oct 1 on or before last_date through last_date.
  b. Define previous season from prior Oct 1 through prior May 31.
  c. seasonal_target_date = target_end_date - 364 days, find nearest observation.
  d. If last_season_peak > 0 and seasonal_target_value found:
     forecast = seasonal_target_value * (this_season_peak / last_season_peak)
  e. Fallback 1: multi-year mean at offsets [364, 728, 1092].
  f. Fallback 2: mean of last 3 observations.

Applicability: The trend extrapolation captures active growth/decline phases better
than seasonal ratio which assumes last year's phase repeats exactly. For medium and
long lags, the seasonal logic from the parent is preserved unchanged.

Deviation from parent: The parent used seasonal ratio for short lag. This implementation
replaces it with linear trend extrapolation on the last 4 observations, which better
captures the current trajectory during rapid growth or decline phases.
"""

import json
import os
import pandas as pd
import numpy as np


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    idx = diffs.idxmin()
    return float(df["admissions"].iloc[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for zero observations
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days > 60:
        # Long lag: Peak-Ratio Scaled Seasonal Analogue (same as parent)
        year = last_date.year
        oct1 = pd.Timestamp(year=year, month=10, day=1)
        if last_date < oct1:
            oct1 = pd.Timestamp(year=year - 1, month=10, day=1)

        current_season_mask = (df["date"] >= oct1) & (df["date"] <= last_date)
        current_season = df[current_season_mask]

        if len(current_season) > 0:
            this_season_peak = float(current_season["admissions"].max())
        else:
            this_season_peak = 0.0

        prev_season_start = oct1 - pd.DateOffset(years=1)
        prev_season_end = pd.Timestamp(year=oct1.year, month=5, day=31)

        prev_season_mask = (df["date"] >= prev_season_start) & (
            df["date"] <= prev_season_end
        )
        prev_season = df[prev_season_mask]

        if len(prev_season) > 0:
            last_season_peak = float(prev_season["admissions"].max())
        else:
            last_season_peak = 0.0

        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_target_value = find_seasonal_analogue(df, seasonal_target_date)

        if last_season_peak > 0 and seasonal_target_value is not None:
            forecast = seasonal_target_value * (this_season_peak / last_season_peak)
        else:
            values = []
            for offset in [364, 728, 1092]:
                seasonal_date = target_end_date - pd.Timedelta(days=offset)
                val = find_seasonal_analogue(df, seasonal_date)
                if val is not None:
                    values.append(val)
            if len(values) > 0:
                forecast = float(np.mean(values))
            else:
                n = min(3, len(df))
                forecast = float(df["admissions"].iloc[-n:].mean())
    else:
        # Short and medium lag
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_last_date = last_date - pd.Timedelta(days=364)

        seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
        seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

        seasonal_usable = (
            seasonal_analogue_target is not None
            and seasonal_analogue_last is not None
            and seasonal_analogue_last > 0
        )

        if gap_days <= 21:
            # Trend extrapolation on last min(4, n) observations
            n_obs = min(4, len(df))
            if n_obs >= 3:
                recent = df.iloc[-n_obs:]
                y = recent["admissions"].values.astype(float)
                x = np.arange(n_obs, dtype=float)

                # Linear regression: y = intercept + slope * x
                x_mean = x.mean()
                y_mean = y.mean()
                ss_xx = np.sum((x - x_mean) ** 2)
                ss_xy = np.sum((x - x_mean) * (y - y_mean))

                if ss_xx > 0:
                    slope = ss_xy / ss_xx
                    intercept = y_mean - slope * x_mean
                    x_target = (target_end_date - recent["date"].iloc[0]).days / 7.0
                    forecast = intercept + slope * x_target
                else:
                    forecast = float(y[-1])

                # Fallback if non-finite
                if not np.isfinite(forecast):
                    forecast = float(df["admissions"].iloc[-1])
            else:
                # Fewer than 3 observations: use last_obs
                forecast = float(df["admissions"].iloc[-1])
        else:  # 22 <= gap_days <= 60
            n = min(3, len(df))
            recent_mean = float(df["admissions"].iloc[-n:].mean())
            if seasonal_usable:
                ratio = seasonal_analogue_target / seasonal_analogue_last
                forecast = recent_mean * ratio
            else:
                forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```