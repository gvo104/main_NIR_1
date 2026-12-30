

```python
"""
Short-lag seasonal-ratio persistence for Texas influenza hospital admissions.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv and filter to rows with date <= issue_date, sort by date.
- If no rows remain or the last admission is missing, write 0.0.
- Let d be the last date and v the last admission.
- If (target_end_date - d).days > 28, set prediction = max(0.0, v) (pure persistence).
- Otherwise (short-lag case):
  - Find s_t: the row whose date is closest to (target_end_date - 364 days).
    On ties, choose the earlier date. If the closest row is farther than 7 days,
    treat as missing.
  - Find s_b: the row whose date is closest to (d - 364 days).
    On ties, choose the earlier date. If the closest row is farther than 7 days,
    treat as missing.
  - If either s_t or s_b is missing, or s_b <= 0, fall back to pure persistence.
  - Otherwise, ratio = min(2.0, max(0.5, s_t / s_b)) and
    prediction = max(0.0, v * ratio).

Rationale:
When the latest observation is within 28 days of the target week, the prior-year
week-to-week change (ratio of the target-week's prior-year value to the last-observed
week's prior-year value) captures the seasonal trajectory. Multiplying the current
last observation by this ratio adjusts for the expected seasonal movement between
the last observed week and the target week, reducing underprediction in rising
flu weeks.

Deviation from parent:
The parent used pure persistence for all origins. This version adds a seasonal
ratio adjustment only for short-lag origins (gap <= 28 days), falling back to
pure persistence when the prior-year reference points are unavailable or
degenerate.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no rows, prediction = 0.0
    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_admissions = df["admissions"].iloc[-1]

        if pd.isna(last_admissions):
            prediction = 0.0
        else:
            v = float(last_admissions)
            gap_days = (target_end_date - last_date).days

            if gap_days > 28:
                # Long-lag: pure persistence
                prediction = max(0.0, v)
            else:
                # Short-lag: seasonal ratio adjustment
                # Find s_t: closest to target_end_date - 364 days
                target_prior = target_end_date - pd.Timedelta(days=364)
                # Find s_b: closest to last_date - 364 days
                base_prior = last_date - pd.Timedelta(days=364)

                s_t_val = None
                s_b_val = None

                # Find closest to target_prior
                diffs_t = (df["date"] - target_prior).abs()
                min_diff_t = diffs_t.min()
                if min_diff_t <= pd.Timedelta(days=7):
                    # All rows at minimum distance; df is sorted by date so
                    # first match is the earliest date (tie-break rule)
                    candidates_t = df[diffs_t == min_diff_t]
                    s_t_val = float(candidates_t["admissions"].iloc[0])

                # Find closest to base_prior
                diffs_b = (df["date"] - base_prior).abs()
                min_diff_b = diffs_b.min()
                if min_diff_b <= pd.Timedelta(days=7):
                    candidates_b = df[diffs_b == min_diff_b]
                    s_b_val = float(candidates_b["admissions"].iloc[0])

                if s_t_val is None or s_b_val is None or s_b_val <= 0:
                    # Fallback to pure persistence
                    prediction = max(0.0, v)
                else:
                    ratio = min(2.0, max(0.5, s_t_val / s_b_val))
                    prediction = max(0.0, v * ratio)

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```