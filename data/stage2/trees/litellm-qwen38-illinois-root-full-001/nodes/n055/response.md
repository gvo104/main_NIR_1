

```python
#!/usr/bin/env python3
"""
Long-lag prior-year local annual median for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2:
  Short-lag: 4-week trend-persistence blend (same as parent).
  (1) Take last 4 observations, fit linear regression on week index.
  (2) Extrapolate to target_end_date.
  (3) Blend 50/50 with persistence (last observed value).
  (4) Clamp to >= 0.
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28 (long-lag):
  anchor = target_end_date - 364 days
  local = rows with abs((date - anchor).days) <= 14
  If local is nonempty: forecast = median of local admissions.
  If local is empty: fallback to median of prior-year rows in target month,
  then median of all rows, then 0.
- Final: clamp to >= 0, write to prediction.json.

Deviation from parent (n012-d000): The long-lag branch now uses the median of
all prior-year observations within ±14 days of the anchor (target_end_date - 364),
rather than selecting only the single closest observation. This reduces
week-to-week variance on the long-lag origins while preserving the
seasonal date alignment.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= issue_date].sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28 and len(df) >= 2:
            # Short-lag: trend-persistence blend with 4-week window
            n = min(4, len(df))
            window = df.iloc[-n:].reset_index(drop=True)

            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]

            x = np.arange(n, dtype=float)

            # Fit linear regression
            coeffs = np.polyfit(x, y, 1)
            slope, intercept = coeffs

            # Extrapolate to target_end_date
            x_target = (target_end_date - first_date).days / 7.0
            trend_forecast = slope * x_target + intercept
            trend_forecast = max(0.0, float(trend_forecast))

            # Persistence
            persistence = float(df.iloc[-1]["admissions"])

            # 50/50 blend
            forecast = 0.5 * trend_forecast + 0.5 * persistence
            forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: prior-year local annual median
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            # Rows within ±14 days of anchor
            mask_14 = date_diffs <= pd.Timedelta(days=14)
            local = df[mask_14]

            if len(local) > 0:
                forecast = float(local["admissions"].median())
            else:
                # Fallback: median of prior-year rows in target month
                target_month = target_end_date.month
                prior_year = target_end_date.year - 1

                month_mask = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prior_year
                )
                if month_mask.any():
                    forecast = float(df.loc[month_mask, "admissions"].median())
                else:
                    # Last resort: overall median
                    forecast = float(df["admissions"].median()) if len(df) > 0 else 0.0

            # Guard against NaN/Inf
            if np.isnan(forecast) or np.isinf(forecast):
                forecast = float(df["admissions"].median()) if len(df) > 0 else 0.0

            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```