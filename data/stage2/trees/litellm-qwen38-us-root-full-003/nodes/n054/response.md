

```python
"""
Seasonal-anchored trend for fresh origins.

Mechanism:
- If gap_days (target_end_date - last_obs_date) <= 28 days:
  Fit a linear regression on the last min(6, n) observations using sequential
  day_index (0, 1, 2, ...). Extrapolate to the day_index corresponding to
  target_end_date. Compute R².
  - If R² >= 0.5 and seasonal_val is available:
      forecast = 0.75 * linear_forecast + 0.25 * seasonal_val
  - If 0.3 <= R² < 0.5 and seasonal_val is available:
      forecast = 0.5 * linear_forecast + 0.5 * seasonal_val
  - If R² < 0.3:
      forecast = last_val (persistence)
  - If seasonal_val is None:
      Use pure linear_forecast if R² >= 0.3 and valid, else persistence.
- If gap_days is 29-91: blend 50/50 between persistence and prior-year
  same-week seasonal value (closest observation within 28 days of
  target_end_date - 364 days).
- If gap_days > 91: blend 30/70 (persistence/seasonal) to weight the seasonal
  signal more when the last observation is months old.

Seasonal anchor: closest observation within 28 days of (target_end_date - 364 days).

Fallbacks:
- Fewer than 3 observations in the trend window -> persistence
- Nonfinite or negative forecast -> clip to 0 or fall back to persistence
- No seasonal match found -> pure linear (fresh) or persistence (stale)
- Empty history after filtering -> prediction 0

This direction targets the parent's weakness on fresh origins where the linear
trend underestimates magnitude during accelerating flu seasons. Blending with
the prior-year same-week value anchors the forecast to expected seasonal
magnitude while preserving the trend direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)
    else:
        issue_date = target_end_date

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: only observations published by issue_date and before target
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    # Fallback: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Get last observation
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    # Compute seasonal anchor: target_end_date minus 364 days
    seasonal_anchor = target_end_date - pd.Timedelta(days=364)

    # Find closest observation within 28 days of seasonal_anchor
    date_diffs = (df["date"] - seasonal_anchor).abs()
    min_diff = date_diffs.min()

    seasonal_val = None
    if min_diff <= pd.Timedelta(days=28):
        mask = date_diffs <= pd.Timedelta(days=28)
        candidates = df[mask].copy()
        candidates["abs_diff"] = (candidates["date"] - seasonal_anchor).abs()
        candidates = candidates.sort_values(["abs_diff", "date"])
        seasonal_val = float(candidates["admissions"].iloc[0])

    # Compute gap in days
    gap_days = (target_end_date - last_date).days

    # Main logic based on gap
    if gap_days <= 28:
        # Seasonal-anchored linear trend extrapolation for fresh origins
        n_points = min(6, len(df))
        if n_points < 3:
            forecast = last_val
        else:
            # Take the last n_points observations
            recent = df.iloc[-n_points:].reset_index(drop=True)
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_points, dtype=float)  # 0, 1, 2, ..., n-1

            # Target day_index: last index + gap in weeks
            x_target = (n_points - 1) + gap_days / 7.0

            # Fit linear regression: y = a + b*x
            coeffs = np.polyfit(x, y, 1)
            b, a = coeffs  # slope, intercept

            # Compute R²
            y_pred = a + b * x
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            if ss_tot > 0:
                r_squared = 1.0 - ss_res / ss_tot
            else:
                r_squared = 0.0

            # Extrapolate
            linear_forecast = a + b * x_target

            # Validate linear forecast
            linear_valid = (
                np.isfinite(linear_forecast) and linear_forecast >= 0
            )

            if not linear_valid:
                forecast = last_val
            elif r_squared >= 0.5 and seasonal_val is not None:
                forecast = 0.75 * linear_forecast + 0.25 * seasonal_val
            elif 0.3 <= r_squared < 0.5 and seasonal_val is not None:
                forecast = 0.5 * linear_forecast + 0.5 * seasonal_val
            elif r_squared < 0.3:
                forecast = last_val
            else:
                # R² >= 0.3 but seasonal_val is None: use pure linear
                forecast = linear_forecast

    elif gap_days <= 91:
        if seasonal_val is not None:
            forecast = 0.5 * last_val + 0.5 * seasonal_val
        else:
            forecast = last_val
    else:
        if seasonal_val is not None:
            forecast = 0.3 * last_val + 0.7 * seasonal_val
        else:
            forecast = last_val

    # Fallback: zero or missing last_val -> use seasonal when available
    if (not np.isfinite(last_val) or last_val == 0) and seasonal_val is not None:
        forecast = seasonal_val

    # Replace nonfinite values with last_val
    if not np.isfinite(forecast):
        forecast = last_val if np.isfinite(last_val) else 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```