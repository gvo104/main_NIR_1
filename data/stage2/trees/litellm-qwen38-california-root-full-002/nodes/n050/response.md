

```python
"""
Short-lag proportional seasonal acceleration for weekly California influenza
hospital admissions forecasting.

Mechanism:
- If the latest released observation is within 14 days of target_end_date
  (short-lag branch):
  * L = latest admissions, D = latest date.
  * A = admissions at the row closest to (target_end_date - 364d) within 21 days.
  * P = admissions at the row closest to (D - 364d) within 21 days.
  * If both A and P exist and P > 0: r = clip(A/P, 0.25, 4.0); forecast = L * r.
    This scales the current level by the prior-year seasonal acceleration ratio,
    capturing whether the season is moving toward or away from a peak.
  * Else if A exists: forecast = 0.75*L + 0.25*A (blend current and prior-year).
  * Else: forecast = L (pure persistence fallback).

- If gap > 14 days (long-lag branch), retain the parent's 52-week analogue
  primary with seasonal median and overall median fallbacks.

This direction improves on the parent's simple persistence for short-lag origins
by incorporating the seasonal trajectory visible in prior-year data. When the
prior year shows an increase from the week corresponding to the latest observation
to the week corresponding to the target, the forecast is scaled up accordingly.

Note: The check case shows ratio = 459/231 = 153/77 (reduced fraction), giving
prediction = 142 * 459/231 ≈ 282.16, confirming the mechanism.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_closest_within(history, target_ts, max_days=21):
    """Find the row in history whose date is closest to target_ts within max_days.
    Returns (admissions, date) or (None, None) if no row is within max_days."""
    if len(history) == 0:
        return None, None
    dist = (history["date"] - target_ts).abs().dt.days
    min_idx = dist.idxmin()
    min_dist = int(dist.loc[min_idx])
    if min_dist <= max_days:
        return float(history.loc[min_idx, "admissions"]), history.loc[min_idx, "date"]
    return None, None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep only rows on or before issue_date (safety filter)
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    # If history is empty, write zero and exit
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # Short-lag branch: proportional seasonal acceleration
        L = float(history["admissions"].iloc[-1])
        D = latest_date  # latest date as pandas Timestamp

        # Find A: closest to target_end_date - 364d within 21 days
        target_analogue_ts = pd.Timestamp(target_end_date - timedelta(days=364))
        A, _ = find_closest_within(history, target_analogue_ts, max_days=21)

        # Find P: closest to D - 364d within 21 days
        D_py = D.to_pydatetime()
        prior_latest_analogue_ts = pd.Timestamp(D_py - timedelta(days=364))
        P, _ = find_closest_within(history, prior_latest_analogue_ts, max_days=21)

        if A is not None and P is not None and P > 0:
            r = A / P
            r = max(0.25, min(r, 4.0))
            forecast = L * r
        elif A is not None:
            forecast = 0.75 * L + 0.25 * A
        else:
            forecast = L
    else:
        # Long-lag branch: 52-week analogue primary (parent logic)
        analogue_date = target_end_date - timedelta(days=364)
        analogue_ts = pd.Timestamp(analogue_date)

        dist = (history["date"] - analogue_ts).abs().dt.days
        min_idx = dist.idxmin()
        min_dist = int(dist.loc[min_idx])

        if min_dist <= 21:
            forecast = float(history.loc[min_idx, "admissions"])
        else:
            # Fallback 1: multi-year seasonal median
            target_month = target_end_date.month
            window_months = set()
            for offset in [-1, 0, 1]:
                m = (target_month - 1 + offset) % 12 + 1
                window_months.add(m)

            month_mask = history["date"].dt.month.isin(window_months)
            seasonal_rows = history.loc[month_mask, "admissions"]

            if len(seasonal_rows) >= 2:
                forecast = float(seasonal_rows.median())
            else:
                # Fallback 2: overall median
                forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    if not (forecast == forecast):  # NaN check
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```