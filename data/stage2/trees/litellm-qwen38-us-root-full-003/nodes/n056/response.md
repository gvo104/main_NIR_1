

```python
"""
Momentum-adjusted persistence for short-lag origins.

Mechanism:
- If the gap between the last observation and target_end_date is <= 28 days, use
  momentum-adjusted persistence: forecast = last_val + 0.3 * (last_val - prev_val).
  This captures the direction of the seasonal curve (rising or falling phase)
  without over-extrapolating. The alpha=0.3 is conservative to avoid overshooting
  at seasonal peaks where the trend reverses.
- If the gap is 29-91 days, blend 50/50 between persistence and the prior-year
  same-week seasonal value.
- If the gap is > 91 days, use the prior-year same-week seasonal value ALONE.
  Rationale: when the gap exceeds 91 days, the last observation is from a completely
  different seasonal phase. Including it biases the forecast toward the off-season level.

The seasonal anchor is target_end_date minus 364 days (one full year in weeks).
The seasonal value is the admissions count from the closest observation within
28 days of that anchor (ties broken by earlier date).

Fallbacks:
- Empty history after filtering -> prediction 0
- Missing issue_date in task.json -> use target_end_date as the release cutoff
- len(df) < 2 in short-lag branch -> fall back to pure persistence (last_val)
- No seasonal match found (gap > 91) -> fall back to pure persistence
- Zero or missing last_val -> use seasonal value when available
- Negative or non-finite result -> clip to 0

This is a modification of the parent (n012) where the gap<=28 branch previously
used pure persistence. The change adds a momentum term to track the direction of
the seasonal curve on the 28 short-lag origins.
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
        # Momentum-adjusted persistence: add fraction of most recent WoW change
        if len(df) >= 2:
            prev_val = float(df["admissions"].iloc[-2])
            forecast = last_val + 0.3 * (last_val - prev_val)
        else:
            # Fallback: not enough history for momentum, use pure persistence
            forecast = last_val
    elif gap_days <= 91:
        if seasonal_val is not None:
            forecast = 0.5 * last_val + 0.5 * seasonal_val
        else:
            forecast = last_val
    else:
        # Use pure seasonal value for long gaps (>91 days)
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