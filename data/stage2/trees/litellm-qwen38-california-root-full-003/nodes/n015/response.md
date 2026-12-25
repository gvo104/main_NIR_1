

```python
"""
Long-lag seasonal naive anchor for weekly California influenza hospital admissions.

Mechanism:
- When the gap between the last observation and target_end_date exceeds 21 days,
  the recent observations are off-season (e.g., spring data used to forecast autumn).
  In this case, we use the nearest prior-year same-week observation
  (target_end_date - 364 days) as the forecast, preserving seasonal timing
  without off-season scaling.
- When the gap is 21 days or less, we use the last finite observation (persistence).

Fallbacks:
- If no finite rows: predict 0.
- If fewer than 3 finite rows: predict mean of finite rows.
- If no observation within 21 days of target_ly: use mean of finite rows within
  21 days of target_ly - 364 days (two years prior); if none, use last finite value.
- Non-finite predictions are replaced with 0.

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
        # Long-lag branch: use nearest prior-year same-week observation
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Find nearest row to target_ly
        diffs = (df["date"] - target_ly).abs()
        min_diff_idx = diffs.idxmin()
        min_diff_days = diffs.loc[min_diff_idx].days

        if min_diff_days <= 21:
            candidate = float(df["admissions"].iloc[min_diff_idx])
            if np.isfinite(candidate):
                pred = candidate
            else:
                # Non-finite candidate, fall through to last finite value
                pred = float(df["admissions"].iloc[-1])
        else:
            # No candidate within 21 days of target_ly
            # Try target_ly - 364 days (two years before target)
            target_ly2 = target_ly - pd.Timedelta(days=364)
            diffs2 = (df["date"] - target_ly2).abs()
            mask = diffs2 <= pd.Timedelta(days=21)
            if mask.any():
                pred = float(df.loc[mask, "admissions"].mean())
            else:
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