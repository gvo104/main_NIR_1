

```python
"""
Multi-Week Seasonal Average for weekly California influenza hospital admissions.

Mechanism: Compute the same-week-last-year date (target_end_date - 364 days).
Collect all observations whose date falls within ±14 days of that date and
take their mean as the forecast. If no observations fall in the window, fall
back to the single closest observation to the same-week-last-year date.

Applicability: Works for both short-lag and long-lag origins. By averaging
multiple nearby weeks, it reduces the stochastic noise of a single-week
seasonal anchor, producing a more stable forecast without biasing the
seasonal level.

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

    n = len(df)

    # --- Edge case: empty history ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Main mechanism: multi-week seasonal average ---
    target_ly = target_end_date - pd.Timedelta(days=364)
    window_start = target_ly - pd.Timedelta(days=14)
    window_end = target_ly + pd.Timedelta(days=14)

    mask = (df["date"] >= window_start) & (df["date"] <= window_end)
    in_window = df[mask]

    if len(in_window) >= 1:
        pred = float(in_window["admissions"].mean())
    else:
        # Fallback: single closest observation to target_ly
        diffs = (df["date"] - target_ly).abs()
        idx = diffs.idxmin()
        pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```