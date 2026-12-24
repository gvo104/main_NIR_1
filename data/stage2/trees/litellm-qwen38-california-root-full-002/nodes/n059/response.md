

```python
"""
Multiplicative level-times-seasonal-index model for short-lag origins.

Mechanism:
- For short-lag origins (gap <= 60 days between latest history date and target_end_date):
  1. Level = median of the last 4 admissions (use last 3 if only 3 available;
     use last 2 if only 2; use last 1 if only 1).
  2. S = 52-week seasonal anchor (same logic as parent: nearest row to
     target_end_date - 364 days within 14 days, with fallbacks).
  3. For each of the last N current dates (N = number used for Level), look
     for a row within 7 days of (date - 364 days). Collect all found values.
  4. If at least 1 corresponding last-year row found with value > 0:
     seasonal_ratio = S / median(corresponding_last_year_values)
     Forecast = Level * seasonal_ratio, clipped to [0, 5*Level].
  5. If no corresponding last-year rows found or all zero:
     Fall back to parent's additive blend 0.7*P + 0.3*S where P = latest admission.
  6. If S nonfinite, use Level.

- For long-lag origins (gap > 60 days):
  Retain parent's branch unchanged: multi-year same-week seasonal median
  (rows within 7 days of target_end_date - 364*k for k=1,2,...) scaled by
  the latest valid same-week-last-year ratio clipped to [0.5, 1.5].

This direction improves on the parent's additive blend by using a multiplicative
model that better captures the interaction between level and season, particularly
when the current season's intensity differs from last year's.

No material deviation from the selected direction was necessary.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def parent_logic(history, target_end_date):
    """Parent's original 52-week analogue logic with fallbacks."""
    analogue_date = target_end_date - timedelta(days=364)
    analogue_ts = pd.Timestamp(analogue_date)

    dist_days = (history["date"] - analogue_ts).abs().dt.days
    min_dist_idx = dist_days.idxmin()
    min_dist = int(dist_days.loc[min_dist_idx])

    if min_dist <= 14:
        forecast = float(history.loc[min_dist_idx, "admissions"])
    else:
        # Fallback 1: ISO week match in the analogue's ISO year
        iso_year, iso_week, _ = analogue_date.isocalendar()
        iso_cal = history["date"].dt.isocalendar()
        mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
        candidates = history.loc[mask, "admissions"]

        if len(candidates) > 0:
            forecast = float(candidates.median())
        else:
            # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
            year = analogue_date.year
            nov_start = pd.Timestamp(year=year, month=11, day=1)
            jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
            mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
            candidates2 = history.loc[mask2, "admissions"]

            if len(candidates2) > 0:
                forecast = float(candidates2.median())
            else:
                # Fallback 3: overall median
                forecast = float(history["admissions"].median())

    return forecast


def find_nearest_row(history, target_date, max_days=14):
    """
    Find the nearest row in history to target_date within max_days.
    Ties are broken by choosing the earlier date.
    Returns the row (Series) or None if no row within max_days.
    """
    target_ts = pd.Timestamp(target_date)
    dist_days = (history["date"] - target_ts).abs().dt.days
    min_dist = int(dist_days.min())

    if min_dist > max_days:
        return None

    min_mask = dist_days == min_dist
    min_rows = history.loc[min_mask]

    if len(min_rows) == 0:
        return None

    min_rows_sorted = min_rows.sort_values("date")
    return min_rows_sorted.iloc[0]


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep rows on or before issue_date
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    latest_history_date = history["date"].iloc[-1].to_pydatetime()
    gap = (target_end_date - latest_history_date).days

    if gap <= 60:
        # Short-lag branch: multiplicative level-times-seasonal-index
        n = len(history)

        # Step 1: Level = median of last N admissions
        if n >= 4:
            level_window = history["admissions"].iloc[-4:]
        elif n == 3:
            level_window = history["admissions"].iloc[-3:]
        elif n == 2:
            level_window = history["admissions"].iloc[-2:]
        else:
            level_window = history["admissions"].iloc[-1:]

        Level = float(level_window.median())

        # Step 2: S = 52-week seasonal anchor (parent's logic)
        S = parent_logic(history, target_end_date)

        # Step 6: If S nonfinite, use Level
        if not np.isfinite(S):
            forecast = Level
        else:
            # Step 3: Find corresponding last-year rows
            # Use the same dates as the level window
            level_dates = history["date"].iloc[-len(level_window):].tolist()
            last_year_values = []

            for d in level_dates:
                target_ly = d.to_pydatetime() - timedelta(days=364)
                target_ly_ts = pd.Timestamp(target_ly)
                dist = (history["date"] - target_ly_ts).abs().dt.days
                min_d = int(dist.min())
                if min_d <= 7:
                    # Find the nearest row within 7 days
                    min_mask = dist == min_d
                    min_rows = history.loc[min_mask].sort_values("date")
                    val = float(min_rows.iloc[0]["admissions"])
                    last_year_values.append(val)

            # Step 4: If at least 1 corresponding last-year row found with value > 0
            positive_values = [v for v in last_year_values if v > 0]

            if len(positive_values) > 0:
                seasonal_ratio = S / float(np.median(positive_values))
                forecast = Level * seasonal_ratio
                # Clip to [0, 5*Level]
                forecast = float(np.clip(forecast, 0.0, 5.0 * Level))
            else:
                # Step 5: Fall back to parent's additive blend
                P = float(history["admissions"].iloc[-1])
                if not np.isfinite(P):
                    forecast = S
                else:
                    forecast = 0.7 * P + 0.3 * S
    else:
        # Long-lag branch: parent's multi-year same-week seasonal median with scale
        first_history_date = history["date"].iloc[0].to_pydatetime()
        candidates = []

        k = 1
        while True:
            anchor = target_end_date - timedelta(days=364 * k)
            if anchor < first_history_date:
                break
            anchor_ts = pd.Timestamp(anchor)
            mask = (history["date"] - anchor_ts).abs().dt.days <= 7
            rows = history.loc[mask, "admissions"]
            candidates.extend(rows.tolist())
            k += 1

        if len(candidates) > 0:
            base = float(np.median(candidates))

            # Find scale factor by scanning from latest backward
            scale = 1.0
            for i in range(len(history) - 1, -1, -1):
                d = history["date"].iloc[i]
                d_admissions = float(history["admissions"].iloc[i])
                prior_date = d.to_pydatetime() - timedelta(days=364)
                nearest = find_nearest_row(history, prior_date, max_days=14)
                if nearest is not None:
                    prior_admissions = float(nearest["admissions"])
                    if prior_admissions > 0:
                        ratio = d_admissions / prior_admissions
                        scale = float(np.clip(ratio, 0.5, 1.5))
                        break

            forecast = base * scale
        else:
            # No seasonal candidates found; fall back to parent's logic
            forecast = parent_logic(history, target_end_date)

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```