

```python
#!/usr/bin/env python3
"""
Median Seasonal Analogue Window for weekly California influenza hospital
admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days): Same as parent - local OLS trend on last K=8
  observations projected one step ahead, plus seasonal correction from the
  closest history row to (target_end_date - 364 days) within 21 days.

- Long-lag (gap > 28 days): Instead of using a single closest-row lookup,
  compute analogue_date = target_end_date - 364 days, then collect ALL rows
  within ±10 days of that date. The forecast is the median of those rows'
  admissions. This reduces sensitivity to single-week anomalies around the
  flu peak (e.g., 231, 360, 459 in consecutive weeks).

Fallbacks for long-lag:
- If no rows within ±10 days: find closest row within 21 days, use its value.
- If no row within 21 days: if n >= 4, use median of last 4 observations;
  else use last observation.

Fallbacks for short-lag:
- If n < 4, use last observation.
- If no analogue within 21 days, use trend_proj alone.

All forecasts clipped to nonnegative. Non-finite values replaced with last_obs.

Deviation: None. Implementation follows the direction instructions exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def fit_linear_trend(y, t):
    """Fit OLS y = a + b*t. Returns (a, b)."""
    X = np.column_stack([np.ones(len(y)), t])
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return coeffs[0], coeffs[1]


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28:
        # Short-lag: Local trend + seasonal analogue correction (parent logic)
        if n < 4:
            forecast = last_admissions
        else:
            K = 8
            # Step 1: Local trend from last K observations
            K_use = min(K, n)
            recent_y = df["admissions"].iloc[-K_use:].values.astype(float)
            t = np.arange(K_use, dtype=float)
            a, b = fit_linear_trend(recent_y, t)
            trend_proj = a + b * K_use  # Project one step beyond last obs

            # Step 2: Seasonal correction
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Find closest row to analogue_date
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff = date_diffs.loc[min_diff_idx]

            if min_diff <= pd.Timedelta(days=21):
                # Found analogue within 21 days
                analogue_actual = float(df.loc[min_diff_idx, "admissions"])

                # Take K observations ending at the analogue row
                idx = int(min_diff_idx)
                K2 = min(K, idx + 1)  # Can't use more than available up to that row
                analogue_y = (
                    df["admissions"].iloc[idx - K2 + 1 : idx + 1].values.astype(float)
                )
                t2 = np.arange(K2, dtype=float)
                a2, b2 = fit_linear_trend(analogue_y, t2)
                trend_at_analogue = a2 + b2 * K2

                seasonal_correction = analogue_actual - trend_at_analogue
                forecast = trend_proj + seasonal_correction
            else:
                # No analogue within 21 days, use trend_proj alone
                forecast = trend_proj
    else:
        # Long-lag: Median of rows within ±10 days of annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Collect all rows within ±10 days of analogue_date
        window_mask = (df["date"] - analogue_date).abs() <= pd.Timedelta(days=10)
        window_rows = df[window_mask]

        if len(window_rows) >= 1:
            forecast = float(window_rows["admissions"].median())
        else:
            # No rows within 10 days: find closest row within 21 days
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff = date_diffs.loc[min_diff_idx]

            if min_diff <= pd.Timedelta(days=21):
                forecast = float(df.loc[min_diff_idx, "admissions"])
            else:
                # No row within 21 days
                if n >= 4:
                    forecast = float(df["admissions"].iloc[-4:].median())
                else:
                    forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```