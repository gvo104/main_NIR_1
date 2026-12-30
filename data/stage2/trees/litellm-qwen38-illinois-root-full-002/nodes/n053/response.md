

```python
"""
Shrunk level-shift correction for 52-week long-lag analogue in weekly Illinois
influenza hospital admissions forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28: use persistence (last observed value).
  - If target_lag_days > 28:
    1. Compute parent anchor A: closest observation to target_end_date - 364
       within 7 days, else within 14 days, else median of target month,
       else overall median, else 0.
    2. Compute level-shift correction:
       - C = last admissions value, last_date = last observation date
       - p_date = last_date - 364 days
       - P = closest admissions to p_date within 7 days, else within 14 days
       - If P exists and P > 0 and C >= 0 and A is finite:
           If C == 0: adj = 0.5
           Else: adj = exp(0.25 * log(C / P))
           Clip adj to [0.5, 2.0]
           prediction = A * adj
       - Fallbacks: if P missing or P <= 0, adj = 1 (use A unchanged);
         if A == 0, prediction = 0; if nonfinite, use parent A.
    3. Final clip to finite nonnegative.

Rationale:
  When the last released observation lags the target by more than 28 days,
  the 52-week analogue captures seasonal timing but ignores the level shift
  between the last completed season and the prior year. The log-ratio
  between the last released week (C) and the same week 52 weeks earlier (P)
  estimates a persistent level change. A heavy shrinkage (0.25 multiplier
  on the log ratio) and clipping to [0.5, 2.0] prevent over-correction
  while still adjusting for meaningful level shifts.

Applicability:
  - Short-lag origins (lag <= 28 days): persistence captures current level.
  - Long-lag origins (lag > 28 days): 52-week analogue with shrunk
    level-shift correction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, max_days):
    """Find the closest observation to target_date within max_days.
    Returns the admissions value or None if no observation in range."""
    date_diffs = (df["date"] - target_date).abs()
    within = date_diffs <= pd.Timedelta(days=max_days)
    if within.any():
        idx = date_diffs[within].idxmin()
        return float(df.loc[idx, "admissions"])
    return None


def compute_anchor(df, target_end_date):
    """Compute the parent 52-week seasonal anchor A."""
    anchor_date = target_end_date - pd.Timedelta(days=364)

    # Step 1: closest within 7 days
    val = find_closest(df, anchor_date, 7)
    if val is not None:
        return val

    # Step 2: expand to 14 days
    val = find_closest(df, anchor_date, 14)
    if val is not None:
        return val

    # Step 3: median of same calendar month as target_end_date
    target_month = target_end_date.month
    mask = df["date"].dt.month == target_month
    if mask.sum() > 0:
        return float(df.loc[mask, "admissions"].median())

    # Step 4: overall median
    return float(df["admissions"].median())


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Persistence: use last observed value
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: 52-week seasonal analogue with level-shift correction

            # Compute parent anchor A
            A = compute_anchor(df, target_end_date)

            # Compute level-shift correction
            C = float(df["admissions"].iloc[-1])
            last_date = df["date"].iloc[-1]
            p_date = last_date - pd.Timedelta(days=364)

            # Find P: closest admissions to p_date within 7 days, else 14 days
            P = find_closest(df, p_date, 7)
            if P is None:
                P = find_closest(df, p_date, 14)

            # Apply correction
            if P is not None and P > 0 and C >= 0 and np.isfinite(A):
                if C == 0:
                    adj = 0.5
                else:
                    adj = np.exp(0.25 * np.log(C / P))
                adj = float(np.clip(adj, 0.5, 2.0))
                prediction = A * adj
            else:
                # Fallback: no correction, use A directly
                prediction = A

            # If A is 0, prediction should be 0
            if A == 0:
                prediction = 0.0

            # If nonfinite, fall back to parent A
            if not np.isfinite(prediction):
                prediction = A if np.isfinite(A) else 0.0

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```