

```python
"""
Seasonal-ratio short-lag forecast for weekly New York influenza hospital admissions.

Mechanism:
  1. Read ./input/history.csv and ./input/task.json. Filter history to date <= issue_date.
     Sort by date.
  2. Compute lag = (target_end_date - last_date).days.
  3. If lag <= 21 (short-lag branch):
     a. p_target_date = target_end_date - 364 days. Find the row in history closest
        to p_target_date within 7 days → p_target.
     b. p_last_date = last_date - 364 days. Find the row in history closest to
        p_last_date within 7 days → p_last.
     c. If p_last is found and p_last > 0 and p_target is not None:
        ratio = p_target / p_last; clamp ratio to [0.25, 4.0];
        forecast = last_val * ratio.
     d. Else (fallback): forecast = last_val (persistence).
  4. If lag > 21 (long-lag branch):
     a. analogue_date = target_end_date - 364 days. Find closest row within 7 days
        → prediction.
     b. If not found: prediction = median of all admissions.
  5. Clamp to max(0, forecast). Replace non-finite with 0.
     Write to ./working/prediction.json.

Rationale:
  The multiplicative seasonal ratio (last_val × p_target/p_last) captures the
  predictable seasonal shape of flu admissions better than Holt's trend
  extrapolation, which ignores the ~52-week cycle. Holt's discards seasonal
  structure by fitting a single level+trend across 83–138 weeks spanning
  multiple seasonal contexts. The ratio approach explicitly aligns the forecast
  with the prior-year seasonal trajectory at the target date.

Applicability: Works for all 35 rolling origins. The short-lag branch handles
the common case where the last observation is within 3 weeks of the target.
The long-lag branch handles origins where data availability creates a gap > 3 weeks.

Deviations: None. Implements planner direction n031-d000 exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_closest(df, target_ts, tol_days=7):
    """Return the admissions value at the row closest to target_ts within tol_days, or None."""
    if df.empty:
        return None
    diff = (df["date"] - target_ts).abs()
    mask = diff <= pd.Timedelta(days=tol_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(df.loc[closest_idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Keep only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if history.empty:
        prediction = 0.0
    else:
        history_sorted = history.sort_values("date").reset_index(drop=True)
        last_date = history_sorted["date"].iloc[-1]
        last_val = float(history_sorted["admissions"].iloc[-1])
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: seasonal ratio
            p_target_date = target_end_date - pd.Timedelta(days=364)
            p_target = _find_closest(history_sorted, p_target_date, tol_days=7)

            p_last_date = last_date - pd.Timedelta(days=364)
            p_last = _find_closest(history_sorted, p_last_date, tol_days=7)

            if p_last is not None and p_last > 0 and p_target is not None:
                ratio = p_target / p_last
                ratio = min(4.0, max(0.25, ratio))
                prediction = last_val * ratio
            else:
                # Fallback: persistence
                prediction = last_val
        else:
            # Long-lag branch: seasonal naive
            analogue_date = target_end_date - pd.Timedelta(days=364)
            prediction = _find_closest(history_sorted, analogue_date, tol_days=7)
            if prediction is None:
                prediction = float(history_sorted["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```