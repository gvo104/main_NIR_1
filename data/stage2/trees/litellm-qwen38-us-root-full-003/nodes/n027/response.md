

```python
"""
Lag-aware persistence with pure seasonal for long-gap origins.

Mechanism:
- If the gap between the last observation and target_end_date is <= 28 days, use pure
  persistence (last observed value).
- If the gap is 29-91 days, blend 50/50 between persistence and the prior-year
  same-week seasonal value.
- If the gap is > 91 days, use the prior-year same-week seasonal value ALONE.
  Rationale: when the gap exceeds 91 days, the last observation is from a completely
  different seasonal phase (e.g., April tail-end vs November rising phase). Including
  it in a blend biases the forecast toward the off-season level. Using only the
  prior-year same-week value removes this irrelevant signal.

The seasonal anchor is target_end_date minus 364 days (one full year in weeks).
The seasonal value is the admissions count from the closest observation within
28 days of that anchor (ties broken by earlier date).

Fallbacks:
- Empty history after filtering -> prediction 0
- Missing issue_date in task.json -> use target_end_date as the release cutoff
- No seasonal match found (gap > 91) -> fall back to pure persistence
- Zero or missing last_val -> use seasonal value when available

This is a modification of the parent (n012) where the gap>91 branch previously
used a 30/70 blend of persistence and seasonal. The change eliminates the downward
bias from stale off-season observations on the 7 long-gap origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)
    else:
        # Fallback: missing issue_date -> use target_end_date as release cutoff
        issue_date = target_end_date

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: only observations published by issue_date and before target
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    # Fallback: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Get last observation
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    # Compute seasonal anchor: target_end_date minus 364 days
    seasonal_anchor = target_end_date - pd.Timedelta(days=364)

    # Find closest observation within 28 days of seasonal_anchor
    date_diffs = (df["date"] - seasonal_anchor).abs()
    min_diff = date_diffs.min()

    seasonal_val = None
    if min_diff <= pd.Timedelta(days=28):
        mask = date_diffs <= pd.Timedelta(days=28)
        candidates = df[mask].copy()
        candidates["abs_diff"] = (candidates["date"] - seasonal_anchor).abs()
        # Sort by absolute difference, then by date (earlier first for ties)
        candidates = candidates.sort_values(["abs_diff", "date"])
        seasonal_val = float(candidates["admissions"].iloc[0])

    # Compute gap in days
    gap_days = (target_end_date - last_date).days

    # Main logic based on gap
    if gap_days <= 28:
        forecast = last_val
    elif gap_days <= 91:
        if seasonal_val is not None:
            forecast = 0.5 * last_val + 0.5 * seasonal_val
        else:
            forecast = last_val
    else:
        # KEY CHANGE: use pure seasonal value for long gaps (>91 days)
        # instead of the parent's 0.3*last_val + 0.7*seasonal_val blend
        if seasonal_val is not None:
            forecast = seasonal_val
        else:
            forecast = last_val

    # Fallback: zero or missing last_val -> use seasonal when available
    if (not np.isfinite(last_val) or last_val == 0) and seasonal_val is not None:
        forecast = seasonal_val

    # Replace nonfinite values with last_val
    if not np.isfinite(forecast):
        forecast = last_val if np.isfinite(last_val) else 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```