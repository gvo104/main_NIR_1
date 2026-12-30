

```python
"""
Long-lag clipped seasonal-ratio persistence for Texas influenza hospital admissions.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv, filter to rows with date <= issue_date, sort by date.
- If no rows remain or last admission is missing/NaN, prediction = 0.0.
- Let d = last date, v = last admission.
- If (target_end_date - d).days <= 28: prediction = max(0.0, v) (short-lag persistence).
- Otherwise (long-lag):
    - Find s_t: the row in filtered history closest to (target_end_date - 364 days).
    - Find s_b: the row in filtered history closest to (d - 364 days).
    - On ties (equal absolute distance), choose the earlier date.
    - Treat a lookup as missing if the closest row is more than 7 days away.
    - If s_t or s_b is missing, or s_b <= 0: fall back to max(0.0, v).
    - Otherwise: multiplier = min(1.5, max(0.5, s_t / s_b)); prediction = max(0.0, v * multiplier).

Rationale:
The parent (pure persistence, MAE 514.29) repeats stale spring values on the 7
long-lag origins where the last observation lags target_end_date by >28 days.
A clipped prior-year ratio (target-week / base-week) adds target-date dependence
while bounding the multiplier to [0.5, 1.5] to avoid the overprediction seen
with raw seasonal persistence (ratio ~3.39 in the check case would over-predict).

Deviation from parent:
Added the long-lag branch with clipped seasonal-ratio adjustment. Short-lag
origins (gap <= 28 days) remain identical to parent.
"""

import json
import os

import pandas as pd


def find_closest_row(df, target_date, max_days=7):
    """
    Find the row in df whose date is closest to target_date.
    Returns the row (as a Series) or None if the closest is farther than max_days.
    On ties, returns the earlier date.
    """
    if len(df) == 0:
        return None

    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()

    if min_diff > pd.Timedelta(days=max_days):
        return None

    candidates = df[diffs == min_diff]
    if len(candidates) > 1:
        candidates = candidates.sort_values("date")
        return candidates.iloc[0]
    return candidates.iloc[0]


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

    # If no rows or last admission is missing, prediction = 0.0
    if len(df) == 0 or pd.isna(df["admissions"].iloc[-1]):
        prediction = 0.0
    else:
        d = df["date"].iloc[-1]
        v = float(df["admissions"].iloc[-1])

        gap_days = (target_end_date - d).days

        if gap_days <= 28:
            # Short-lag: pure persistence
            prediction = max(0.0, v)
        else:
            # Long-lag: clipped seasonal-ratio persistence
            target_prior = target_end_date - pd.Timedelta(days=364)
            base_prior = d - pd.Timedelta(days=364)

            row_t = find_closest_row(df, target_prior, max_days=7)
            row_b = find_closest_row(df, base_prior, max_days=7)

            if row_t is None or row_b is None:
                # Missing seasonal reference: fall back to persistence
                prediction = max(0.0, v)
            else:
                s_t = float(row_t["admissions"])
                s_b = float(row_b["admissions"])

                if pd.isna(s_t) or pd.isna(s_b) or s_b <= 0:
                    prediction = max(0.0, v)
                else:
                    ratio = s_t / s_b
                    multiplier = min(1.5, max(0.5, ratio))
                    prediction = max(0.0, v * multiplier)

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0 or not pd.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```