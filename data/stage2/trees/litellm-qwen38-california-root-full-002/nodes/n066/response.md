

```python
#!/usr/bin/env python3
"""
Calendar-aligned weighted seasonal regression for weekly California influenza
hospital admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days, n >= 10): Fit weighted least squares regression
  of admissions on [1, sin(2*pi*iso_week/52), cos(2*pi*iso_week/52), t] where
  t is the 0-based row index. Exponential decay weights w_i = exp(-lambda *
  (n-1-i)) with lambda = ln(2)/26 (half-life 26 weeks) give more influence
  to recent observations. The WLS is solved by transforming to
  (W^0.5 * X) beta = (W^0.5 * y) and using np.linalg.lstsq.

  Key deviation from parent: The trend target t_target is now computed as
  (n-1) + h_weeks where h_weeks = max(1.0, gap_days/7.0), rather than
  t_target = n. This correctly aligns the forecast horizon to the actual
  calendar gap between the last observation and target_end_date. For a
  14-day gap (2 weeks), the parent used t_target = n (one step beyond the
  last row), but the correct value is (n-1) + 2 = n + 1, properly
  extrapolating the linear trend two weekly steps forward.

- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364
  days) as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Applicability: The seasonal regression requires at least 10 observations.
With exponential weighting and correct calendar alignment, the model adapts
to level changes in the most recent weeks while properly accounting for the
actual forecast horizon. For the control check (target 2024-11-23, last
obs 2024-11-09=142, gap=14 days, n=111), h_weeks=2.0 and t_target=112.0,
so the forecast extrapolates the rising trend two weeks beyond the last
observation.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: weighted seasonal regression
        n = len(df)
        if n < 10:
            forecast = last_admissions
        else:
            try:
                iso_weeks = df["date"].dt.isocalendar().week.values.astype(float)
                t = np.arange(n, dtype=float)

                # Build feature matrix with intercept
                sin_feat = np.sin(2 * np.pi * iso_weeks / 52.0)
                cos_feat = np.cos(2 * np.pi * iso_weeks / 52.0)
                X = np.column_stack([np.ones(n), sin_feat, cos_feat, t])

                y = df["admissions"].values.astype(float)

                # Exponential decay weights (half-life 26 weeks)
                lam = np.log(2.0) / 26.0
                weights = np.exp(-lam * (n - 1 - np.arange(n)))

                # Transform to unweighted least squares: W^0.5 * X beta = W^0.5 * y
                sqrt_w = np.sqrt(weights)
                X_w = X * sqrt_w[:, np.newaxis]
                y_w = y * sqrt_w

                # Solve using numpy lstsq
                coeffs, residuals, rank, sv = np.linalg.lstsq(X_w, y_w, rcond=None)

                # Target features with calendar-aligned horizon
                target_iso_week = float(target_end_date.isocalendar()[1])
                h_weeks = max(1.0, gap_days / 7.0)
                t_target = (n - 1) + h_weeks
                x_target = np.array(
                    [
                        1.0,
                        np.sin(2 * np.pi * target_iso_week / 52.0),
                        np.cos(2 * np.pi * target_iso_week / 52.0),
                        t_target,
                    ]
                )

                forecast = float(x_target @ coeffs)
            except Exception:
                forecast = last_admissions
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            n = len(df)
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