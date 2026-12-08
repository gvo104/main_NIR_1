```python
#!/usr/bin/env python3
"""
Holt-analogue blend for short-lag origins, with seasonal-ratio adjusted annual
analogue for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6):
  1. Compute damped Holt forecast (alpha=0.5, beta=0.3, phi=0.85) on the last
     min(10, n_rows) observations with H = max(1, round(target_lag_days/7)).
  2. Compute annual analogue: find the observation closest to target_end_date
     minus 364 days. If the absolute date difference is <= 28 days, use that
     row's admissions as analogue_value; otherwise set to None.
  3. If analogue_value is not None and > 0: prediction = 0.7 * holt_forecast
     + 0.3 * analogue_value. Otherwise: prediction = holt_forecast.
  4. Clip to [0, inf).
- For short-lag with n_rows < 6: use last observed value.
- For long-lag origins (target_lag_days > 14 and n_rows >= 55):
  1. Find annual analogue A: observation closest to target_end_date - 364 days.
  2. Take last 4 observations. For each, find closest observation to (date - 364).
     Require within 21 days.
  3. Compute ratio = current_avg / LY_avg, clipped to [0.3, 3.0].
  4. prediction = ratio * A.
  Fallbacks: if LY_avg < 50 or fewer than 4 matches, use plain A.
- For long-lag with n_rows < 55: use median of all admissions.
- Fallback: if n_rows < 4, use last observed value.

Deviation from plan: None. Implementation follows the direction exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """
    Damped Holt exponential smoothing.

    Parameters:
        y: array of observed values (length n >= 2)
        alpha: level smoothing parameter
        beta: trend smoothing parameter
        phi: damping parameter
        H: forecast horizon in steps

    Returns:
        Point forecast for H steps ahead.
    """
    n = len(y)
    S = np.zeros(n)
    T = np.zeros(n)

    S[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        S[t] = alpha * y[t] + (1 - alpha) * (S[t - 1] + T[t - 1])
        T[t] = beta * (S[t] - S[t - 1]) + (1 - beta) * phi * T[t - 1]

    # Forecast: S[n-1] + sum_{h=1}^{H} phi^h * T[n-1]
    forecast = S[n - 1]
    for h in range(1, H + 1):
        forecast += (phi ** h) * T[n - 1]

    return forecast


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

    if n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = float(df["admissions"].iloc[-1])
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: damped Holt + annual analogue blend
        n_window = min(10, n_rows)
        y = df["admissions"].tail(n_window).values.astype(float)
        H = max(1, round(target_lag_days / 7))
        holt_forecast = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)

        # Annual analogue: find observation closest to target_end_date - 364 days
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - target_minus_364).abs()
        idx = date_diffs.idxmin()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=28):
            analogue_value = float(df.loc[idx, "admissions"])
        else:
            analogue_value = None

        if analogue_value is not None and analogue_value > 0:
            prediction = 0.7 * holt_forecast + 0.3 * analogue_value
        else:
            prediction = holt_forecast

        prediction = max(0.0, float(prediction))
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch (unchanged from parent)
        if n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            # Step 1: Annual analogue A
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx = date_diffs.idxmin()
            A = float(df.loc[idx, "admissions"])

            # Step 2: Last 4 observations and their last-year counterparts
            last4 = df.tail(4)
            current_vals = last4["admissions"].values.astype(float)
            current_avg = float(np.mean(current_vals))

            ly_vals = []
            matches = 0
            for _, row in last4.iterrows():
                ly_date = row["date"] - pd.Timedelta(days=364)
                diffs = (df["date"] - ly_date).abs()
                min_diff = diffs.min()
                if min_diff <= pd.Timedelta(days=21):
                    ly_idx = diffs.idxmin()
                    ly_vals.append(float(df.loc[ly_idx, "admissions"]))
                    matches += 1

            # Fallback: if fewer than 4 of last 4 have matching last-year obs
            if matches < 4:
                prediction = A
            else:
                LY_avg = float(np.mean(ly_vals))
                if LY_avg < 50:
                    # Fallback: denominator too small, use plain analogue
                    prediction = A
                else:
                    ratio = current_avg / LY_avg
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    prediction = ratio * A
                    prediction = max(0.0, float(prediction))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df["admissions"].iloc[-1])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```