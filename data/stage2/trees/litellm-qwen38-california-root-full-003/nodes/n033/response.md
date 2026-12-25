

```python
"""
Multi-year seasonal average for long-lag forecasting of weekly California influenza
hospital admissions.

Mechanism:
- When the gap between the last observation and target_end_date exceeds 21 days
  (long-lag branch), we average prior-year same-week observations across all
  available years. For k = 1, 2, 3, we compute target_k = target_end_date - 364*k
  days and collect all observations within 28 days of target_k. The forecast is
  the mean of all collected values. This reduces variance from single-year
  anomalies by pooling multiple years of seasonal data.
- When the gap is 21 days or less (short-lag branch), we use persistence
  (last finite observation).

Fallbacks:
- No finite rows: predict 0.
- Fewer than 3 finite rows: predict mean of finite rows.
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
        # Short-lag branch: persistence
        pred = float(df["admissions"].iloc[-1])

    # --- Final checks: ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```