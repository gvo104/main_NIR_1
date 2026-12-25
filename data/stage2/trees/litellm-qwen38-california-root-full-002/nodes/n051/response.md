

```python
"""
Long-lag additive seasonal increment for weekly California influenza
hospital admissions forecasting.

Mechanism:
- If the latest released observation is within 14 days of target_end_date,
  use it directly as a persistence forecast (short-lag branch).
- If gap > 14 days (long-lag branch):
  - L = latest available admissions, D = latest observation date
  - A = admissions of the row closest to (target_end_date - 364d) within 21d
  - P = admissions of the row closest to (D - 364d) within 21d
  - If both A and P exist: forecast = max(0, L + (A - P))
    This adapts the 52-week analogue by the observed level shift between
    the current season's latest phase and its prior-year counterpart.
  - If only A exists: forecast = A (reduces to parent's 52-week analogue)
  - If neither exists: fall back to multi-year seasonal median (parent logic)

This improves over the pure 52-week analogue by incorporating the current
season's level shift, which is particularly useful when the current season
is running higher or lower than the prior year at the same phase.

Control check (issue_date=2024-11-06, target_end_date=2024-11-16):
  L=151 (2024-04-27), A=360 (2023-11-18), P=26 (2023-04-29)
  forecast = max(0, 151 + (360-26)) = 485
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Safety filter: keep only rows on or before issue_date
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    latest_date = history["date"].iloc[-1]
    latest_admissions = float(history["admissions"].iloc[-1])
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # Persistence branch: latest observation directly estimates current level
        forecast = latest_admissions
    else:
        # Long-lag branch: additive seasonal increment
        L = latest_admissions
        D = latest_date

        # Find A: row closest to (target_end_date - 364d) within 21d
        target_analogue = target_end_date - timedelta(days=364)
        target_analogue_ts = pd.Timestamp(target_analogue)
        history["dist_a"] = (history["date"] - target_analogue_ts).abs().dt.days
        min_dist_a_idx = history["dist_a"].idxmin()
        min_dist_a = int(history.loc[min_dist_a_idx, "dist_a"])

        A = None
        if min_dist_a <= 21:
            A = float(history.loc[min_dist_a_idx, "admissions"])

        # Find P: row closest to (D - 364d) within 21d
        D_py = D.to_pydatetime()
        prior_phase_date = D_py - timedelta(days=364)
        prior_phase_ts = pd.Timestamp(prior_phase_date)
        history["dist_p"] = (history["date"] - prior_phase_ts).abs().dt.days
        min_dist_p_idx = history["dist_p"].idxmin()
        min_dist_p = int(history.loc[min_dist_p_idx, "dist_p"])

        P = None
        if min_dist_p <= 21:
            P = float(history.loc[min_dist_p_idx, "admissions"])

        if A is not None and P is not None:
            # Primary: adaptive seasonal increment
            forecast = max(0.0, L + (A - P))
        elif A is not None:
            # Fallback: pure 52-week analogue (parent behavior)
            forecast = A
        else:
            # Fallback: multi-year seasonal median (parent logic)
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
                forecast = float(history["admissions"].median())

    # Ensure finite and nonnegative
    if not (forecast == forecast):  # NaN check
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```