

```python
"""
Bounded long-lag severity blend around prior-year target for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21): use naive prediction (last observed value).
- For long-lag origins (gap > 21): compute a prior-year anchor at target - 52 weeks
  (exact match, nearest within 7 days, or median of the 48-56 week window). Then compute
  a current/prior severity ratio by dividing the last observed value by the observation
  at last_date - 52 weeks (same lookup logic). The ratio is clipped to [0.5, 2.0] to
  prevent overforecast from sparse spring data. The final prediction is
  0.5 * anchor + 0.5 * anchor * ratio, blending the prior-year target with the
  current-season intensity signal.
- If gap <= 0: prediction is the last observed value.
- Fallbacks: if anchor is missing/<=0, use last_y; if base is missing/<=0, use anchor.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def lookup_value(df, target_date):
    """Look up a value near target_date: exact, nearest within 7 days, median of +/-4 weeks."""
    # Exact match
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - target_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target_date - 4 weeks and target_date + 4 weeks
    lower = target_date - timedelta(weeks=4)
    upper = target_date + timedelta(weeks=4)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        if gap_days <= 0:
            prediction = last_y
        elif gap_days <= 21:
            # Short-lag: naive
            prediction = last_y
        else:
            # Long-lag: bounded severity blend
            # Anchor: value near target - 52 weeks
            anchor_date = target - timedelta(weeks=52)
            anchor = lookup_value(df, anchor_date)

            if anchor is None or anchor <= 0:
                prediction = last_y
            else:
                # Base: value near last_date - 52 weeks
                base_date = last_date - timedelta(weeks=52)
                base = lookup_value(df, base_date)

                if base is None or base <= 0:
                    prediction = anchor
                else:
                    r = last_y / base
                    if not np.isfinite(r) or r <= 0:
                        prediction = anchor
                    else:
                        r = float(np.clip(r, 0.5, 2.0))
                        prediction = 0.5 * anchor + 0.5 * anchor * r

        prediction = max(0.0, prediction)

    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```