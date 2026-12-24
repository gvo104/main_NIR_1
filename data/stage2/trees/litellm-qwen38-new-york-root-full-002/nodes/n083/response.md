

```python
"""
Long-lag YoY-scaled annual analogue for weekly NY influenza hospital admissions.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag): use persistence (forecast = last observed admissions).
- If h > 4 (long-lag):
    a) Compute analogue_date = target_end_date - 364 days.
    b) Find the single row in history with minimum |date_i - analogue_date| (tie: earliest date).
       Set base_val to that row's admissions.
    c) Compute prior_ref_date = last_obs_date - 364 days.
    d) Find the single row in history with minimum |date_i - prior_ref_date| (tie: earliest date).
       If found within 21 days and its value p > 0:
           s = last_val / p; s = clip(s, 0.5, 1.5); forecast = base_val * s
       Otherwise:
           forecast = base_val
- Fallback: if history is empty, forecast = 0.
- Clip: forecast = max(0, forecast).

Rationale: The parent (n040) uses a single-point annual analogue for long-lag
forecasting. This direction adds a year-over-year severity scaling: the ratio
of the latest observation to its own prior-year analogue estimates how much
the current season differs from the prior one. This ratio is clipped to
[0.5, 1.5] to limit the impact of stale-spring noise, and applied to the
annual analogue to capture both phase and level shift.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history, target_date, max_days=None):
    """Find the row closest to target_date. Tie: earliest date.
    If max_days is specified, return None if closest is beyond max_days."""
    date_diffs = (history["date"] - target_date).abs()
    diff_days = date_diffs.dt.days

    # Find minimum difference
    min_diff = diff_days.min()

    if max_days is not None and min_diff > max_days:
        return None

    # Get all rows with minimum difference, choose earliest date
    mask = diff_days == min_diff
    candidates = history[mask]
    # Sort by date to get earliest
    candidates = candidates.sort_values("date")
    return candidates.iloc[0]


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_val = float(history["admissions"].iloc[-1])

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Persistence: use last observed value
            forecast = last_val
        else:
            # Long-lag: annual analogue with YoY scaling
            # Step a-b: Find base analogue
            analogue_date = target_end_date - pd.Timedelta(days=364)
            base_row = find_closest(history, analogue_date)
            if base_row is None:
                base_val = last_val
            else:
                base_val = float(base_row["admissions"])

            # Step c-d: Find prior-year reference for scaling
            prior_ref_date = last_obs_date - pd.Timedelta(days=364)
            prior_ref_row = find_closest(history, prior_ref_date, max_days=21)

            if prior_ref_row is not None:
                p = float(prior_ref_row["admissions"])
                if p > 0:
                    s = last_val / p
                    s = float(np.clip(s, 0.5, 1.5))
                    forecast = base_val * s
                else:
                    forecast = base_val
            else:
                forecast = base_val

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```