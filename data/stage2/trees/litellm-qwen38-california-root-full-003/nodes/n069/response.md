

```python
"""
Damped trend for short-lag branch and multi-year seasonal average for long-lag
forecasting of weekly California influenza hospital admissions.

Mechanism:
- Short-lag branch (gap <= 21 days): Uses a damped linear trend.
  (1) Take the last min(6, n) observations.
  (2) Fit OLS with x=0..m-1 to get slope.
  (3) Compute horizon h = max(0, round(gap / 7)) weeks.
  (4) Forecast = last_obs + slope * sum(phi^i for i in 1..h) where phi=0.7.
  This captures upward or downward momentum while preventing over-extrapolation.
  In rising flu seasons the forecast exceeds the last value; in flat or falling
  periods it stays close to persistence.

- Long-lag branch (gap > 21 days): Multi-year seasonal average.
  For k = 1, 2, 3, compute target_k = target_end_date - 364*k days and
  collect all observations within 28 days of target_k. Forecast is the mean
  of all collected values. This reduces variance from single-year anomalies.

Fallbacks:
- No finite rows: predict 0.
- Fewer than 3 finite rows: predict mean of finite rows.
- Non-finite slope in damped trend: fall back to persistence (last observation).
- No observations found in any prior-year window: fall back to last finite value.
- Non-finite prediction: replace with 0.
- All predictions clipped to >= 0.

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[df["admissions"].notna()].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap > 21:
        # Long-lag branch: multi-year seasonal average
        collected = []
        for k in range(1, 4):
            target_k = target_end_date - pd.Timedelta(days=364 * k)
            mask = (df["date"] - target_k).abs() <= pd.Timedelta(days=28)
            if mask.any():
                collected.extend(df.loc[mask, "admissions"].tolist())

        if collected:
            pred = float(np.mean(collected))
        else:
            # No observations found in any prior-year window
            pred = float(df["admissions"].iloc[-1])
    else:
        # Short-lag branch: damped trend
        # Take last min(6, n) observations
        m = min(6, n)
        recent = df["admissions"].iloc[-m:].values.astype(float)
        last_obs = recent[-1]

        # Fit OLS: y = a + b*x where x = 0, 1, ..., m-1
        x = np.arange(m, dtype=float)
        x_mean = x.mean()
        y_mean = recent.mean()
        denom = np.sum((x - x_mean) ** 2)
        if denom > 0:
            slope = np.sum((x - x_mean) * (recent - y_mean)) / denom
        else:
            slope = 0.0

        if not np.isfinite(slope):
            # Fallback to persistence
            pred = float(last_obs)
        else:
            # Compute horizon in weeks
            h = max(0, round(gap / 7))
            # Damped sum: sum(phi^i for i in 1..h)
            phi = 0.7
            if h > 0:
                damped_sum = sum(phi ** i for i in range(1, h + 1))
            else:
                damped_sum = 0.0

            pred = float(last_obs + slope * damped_sum)

    # --- Final checks: ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```