

```python
"""
Long-lag downward-capped seasonal ratio for Texas influenza hospital admissions.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days,
  use simple persistence (last observation value).
- If the gap is > 21 days, compute prior-year ratios between the target-period level
  and the stale observation's calendar period:
    For offset in [1, 2, 3]:
      t = target_end_date - offset years
      s = d0 - offset years
      Find the single nearest finite observation to t within 14 days -> t_val
      Find the single nearest finite observation to s within 14 days -> s_val
      If both exist and s_val > 0: ratio = t_val / s_val
    r = median(valid ratios)
    If r < 1: prediction = max(0, v0 * r)  [downward seasonal adjustment]
    Else: prediction = v0  [persistence]
- Fallback: if no valid ratios, use v0. If no v0, use 0.

Rationale:
The parent (multi-year absolute median anchor) can overpredict when the current
season's level differs from prior years. The ratio approach is relative: it only
scales down the latest observation when the target period was historically lower
than the stale observation's calendar period. When the target period was
historically higher (ratio >= 1), it falls back to persistence, avoiding the risk
of anchoring to a stale absolute level that may not reflect the current season's
trajectory. This is particularly effective for early-fall targets where spring
peaks have decayed and the target period is seasonally lower.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_nearest_value(df, target_date, max_days=14):
    """Find the single nearest finite observation to target_date within max_days.
    Returns the value as float, or None if no valid match found."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    candidates_masked = mask.values
    if not np.any(candidates_masked):
        return None
    # Among candidates, find the one with minimum absolute time difference
    candidate_indices = np.where(candidates_masked)[0]
    candidate_diffs = diffs.values[candidate_indices]
    best_idx = candidate_indices[np.argmin(candidate_diffs)]
    val = df["admissions"].iloc[best_idx]
    if pd.isna(val):
        return None
    return float(val)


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

    # Find d0/v0: latest non-missing row
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        prediction = 0.0
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            prediction = max(0.0, v0)
        else:
            # Long-lag: compute seasonal ratios between target period and stale period
            ratios = []
            for offset in [1, 2, 3]:
                t = target_end_date - pd.DateOffset(years=offset)
                s = d0 - pd.DateOffset(years=offset)

                t_val = _find_nearest_value(df, t)
                s_val = _find_nearest_value(df, s)

                if t_val is not None and s_val is not None and s_val > 0:
                    ratios.append(t_val / s_val)

            if ratios:
                r = float(np.median(ratios))
                if r < 1:
                    prediction = max(0.0, v0 * r)
                else:
                    prediction = v0
            else:
                prediction = v0

    # Ensure finite nonnegative
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```