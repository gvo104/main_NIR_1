

```python
#!/usr/bin/env python3
"""
Most-recent-ratio multiplicative seasonal forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Read history.csv and task.json.
- Find the last row (last_date, latest).
- Find prior_at_latest: the row in df nearest to (last_date - 365d), trying offsets 365/364/366 with 7-day tolerance.
- Find target_anchor: the row in df nearest to (target_end_date - 365d), trying offsets 365/364/366 with 7-day tolerance.
- If prior_at_latest exists and its value > 0: ratio = latest / prior_at_latest_value. If ratio is nonfinite, set ratio = 1.0.
- If target_anchor exists and its value > 0: prediction = target_anchor_value * ratio.
- Fallbacks: if target_anchor missing or value <= 0, prediction = latest. If prior_at_latest missing, ratio defaults to 1.0. If history empty, prediction = 0.
- Clip to max(0, prediction). No blending with additive or trend.

Deviation from parent: The parent used median of up to 4 ratios and blended 50/50 with additive seasonal + linear trend for short lags (<=30 days).
This implementation uses only the single most-recent ratio with no blending, based on the hypothesis that
the latest ratio best captures current season intensity during rapid seasonal transitions. The parent's
multi-point median dilutes the signal, and the additive/trend blend introduces lag during seasonal shifts.

Control check trace (short_lag case):
  target_end_date=2024-11-23, last_date=2024-11-09, latest=182, lag_days=14
  prior_at_latest: 2024-11-09 - 365d = 2023-11-09 -> nearest 2023-11-11 (427), 2 days away
  target_anchor: 2024-11-23 - 365d = 2023-11-23 -> nearest 2023-11-25 (534), 2 days away
  ratio = 182/427 ≈ 0.4262
  prediction = 534 * 0.4262 ≈ 227.6 (finite, nonnegative, in range [200, 260]) ✓
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def find_prior_year_row(df, ref_date, tolerance_days=7):
    """
    Find the row in df nearest to (ref_date - 365 days), trying offsets 365, 364, 366.
    Returns the matched row or None.
    """
    for offset in (365, 364, 366):
        target = ref_date - pd.Timedelta(days=offset)
        row = find_nearest_row(df, target, tolerance_days)
        if row is not None:
            return row
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Step 1: Find prior_at_latest (prior-year row for the last observation)
        prior_at_latest = find_prior_year_row(df, last_date, tolerance_days=7)

        # Step 2: Find target_anchor (prior-year row for the target date)
        target_anchor = find_prior_year_row(df, target_end_date, tolerance_days=7)

        # Step 3: Compute ratio from the most recent observation
        ratio = 1.0
        if prior_at_latest is not None:
            prior_value = float(prior_at_latest["admissions"])
            if prior_value > 0:
                ratio = latest_admission / prior_value
                if not np.isfinite(ratio):
                    ratio = 1.0

        # Step 4: Compute prediction using target_anchor scaled by ratio
        if target_anchor is not None:
            target_anchor_value = float(target_anchor["admissions"])
            if target_anchor_value > 0:
                prediction = target_anchor_value * ratio
            else:
                prediction = latest_admission
        else:
            prediction = latest_admission

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```