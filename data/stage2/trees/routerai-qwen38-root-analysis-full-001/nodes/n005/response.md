```python
#!/usr/bin/env python3
"""
Short-term linear trend extrapolation for short-lag origins, with annual analogue
fallback for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and len(df) >= 4): Fit an OLS
  linear trend to the last min(6, len(df)) observations and extrapolate to the
  target date. This captures accelerating momentum during flu season ramp-up.
- For long-lag origins (target_lag_days > 14): Use the annual analogue (closest
  observation to target_end_date - 364 days).
- Fallbacks: If len(df) < 4, use last observed value. If fitted slope is negative,
  fall back to last observed value (avoid extrapolating a decrease into an
  uncertain future).

Applicability: The linear trend is most useful during the rising phase of flu
season where weekly admissions show clear positive momentum. The annual analogue
serves as a robust fallback when recent data is stale.

Deviation from plan: None material. The implementation follows the plan exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_date).days

    if target_lag_days <= 14 and n_rows >= 4:
        # Short-lag: linear trend extrapolation
        n_window = min(6, n_rows)
        window = df.tail(n_window)
        y = window["admissions"].values.astype(float)
        x = np.arange(n_window, dtype=float)

        # Fit OLS: y = a + b*x
        coeffs = np.polyfit(x, y, 1)
        b = coeffs[0]
        a = coeffs[1]

        if b < 0:
            # Declining trend: fall back to last observed value
            prediction = float(y[-1])
        else:
            # Extrapolate to target
            x_target = (n_window - 1) + round(target_lag_days / 7)
            prediction = a + b * x_target
            if prediction < 0:
                prediction = 0.0
    elif n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = float(df["admissions"].iloc[-1])
    elif n_rows < 55:
        # Long-lag but insufficient history for annual analogue
        prediction = float(df["admissions"].median())
    else:
        # Long-lag: annual analogue at 364-day (52-week) offset
        target_minus_52 = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - target_minus_52).abs()
        idx = date_diffs.idxmin()
        prediction = float(df.loc[idx, "admissions"])

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```