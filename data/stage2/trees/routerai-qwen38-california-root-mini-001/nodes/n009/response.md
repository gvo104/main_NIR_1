```python
#!/usr/bin/env python3
"""
Weighted Recent Average with Seasonal Fallback for weekly California influenza hospital admissions.

Mechanism:
- For short lags (lag_days <= 28): computes a linearly-weighted average of the last 6 observations
  (or fewer if unavailable), with the most recent observation receiving the highest weight.
  This stays bounded within the range of recent observations, avoiding overshoot/undershoot
  from noisy linear extrapolation.
- For long lags (lag_days > 28): falls back to the same-week-last-year value (364 days prior),
  searching for the closest observation within 14 days. If not found, uses median of observations
  within 21 days. If still not found, uses median of last 12 observations.

Applicability: Best when recent observations are from the same season (short lag) or when
a reliable seasonal anchor exists (long lag). The weighted average captures mild directional
drift without the instability of full linear extrapolation.

No material deviation from the planned mechanism.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    if lag_days <= 28:
        # Short lag: weighted recent average
        N = min(6, len(df))
        y = df["admissions"].iloc[-N:].values.astype(float)
        w = np.arange(1, N + 1, dtype=float)
        forecast = np.dot(w, y) / np.sum(w)
    else:
        # Long lag: seasonal fallback
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)

        # Find closest row within 14 days
        date_diffs = (df["date"] - seasonal_target_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df["admissions"].iloc[min_diff_idx])
        else:
            # Try within 21 days
            mask = date_diffs <= pd.Timedelta(days=21)
            if mask.any():
                forecast = float(df["admissions"].mask(~mask).median())
            else:
                # Fallback: median of last 12 observations
                N_fallback = min(12, len(df))
                forecast = float(df["admissions"].iloc[-N_fallback:].median())

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, float(df["admissions"].iloc[-1]))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```