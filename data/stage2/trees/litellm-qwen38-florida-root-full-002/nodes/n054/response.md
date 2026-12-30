

```python
"""
Most-recent YoY ratio seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv; parse dates, sort ascending.
2. If no rows, write 0.0.
3. Let T = target_end_date.
4. find(x) = exact admissions at x, else nearest within 14 days (ties broken by earlier date), else None.
5. A = find(T - 364 days); if None, A = median(admissions); if no history, 0.0.
6. Let (v, d) = last row. lag = (T - d).days; e = find(d - 364 days).
7. If lag <= 42 and e is not None and e > 0: scale = clamp(v/e, 0.2, 5.0); pred = A * scale.
8. Otherwise pred = A.
9. If pred is non-finite set 0.0, then max(0, pred), and write JSON with key "prediction".

Deviation from parent: Replaces the median of up to 3 YoY ratios with the single most-recent
YoY ratio (from the last observation only). The hypothesis is that at 14-day origins the latest
week is the closest signal to the target, and using only the most-recent ratio captures level
shifts better than a median that would attenuate fresh momentum.
"""

import json
import os
import numpy as np
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns the value if found (exact match or nearest within window_days), else None.
    Ties in distance are broken by earlier date.
    """
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # ±window_days nearest
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - target_date).abs()
        # Sort by distance, then by date (earlier first for ties)
        candidates = candidates.sort_values(["distance", "date"])
        return float(candidates.iloc[0]["admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # If no rows, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Step 5: Find annual analogue A at T - 364 days
    lookup_date = target_end_date - pd.Timedelta(days=364)
    A = find_value_at_date(df, lookup_date, window_days=14)

    if A is None:
        A = float(df["admissions"].median())

    # Step 6: Get last row values
    v = float(df.iloc[-1]["admissions"])
    d = df.iloc[-1]["date"]
    lag = (target_end_date - d).days
    e = find_value_at_date(df, d - pd.Timedelta(days=364), window_days=14)

    # Step 7-8: Apply most-recent YoY ratio scaling or use A directly
    if lag <= 42 and e is not None and e > 0:
        scale = v / e
        scale = max(0.2, min(5.0, scale))
        pred = A * scale
    else:
        pred = A

    # Step 9: Handle non-finite and clamp to nonnegative
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, float(pred))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```