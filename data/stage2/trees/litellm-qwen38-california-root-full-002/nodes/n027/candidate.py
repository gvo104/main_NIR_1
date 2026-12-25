"""
Spike-capped persistence for short-lag origins.

Mechanism: When the gap between the last released observation and the target
end date is <= 60 days, we use a spike-capped persistence forecast. The last
admissions value is capped at 2x the median of the last 4 weeks (or fewer if
history has fewer rows, minimum 2). This prevents single-week spikes from
inflating the forecast while leaving normal weeks unchanged.

When the gap > 60 days (stale origins), we use the multi-year same-week
seasonal median from the parent.

Fallbacks:
- If fewer than 2 rows available, use last_admissions directly.
- If last_admissions is missing or nonfinite, use med4.
- If history is empty, output 0.

No division is used. All date alignment is via calendar dates from task.json.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def stale_branch(history, target_end_date):
    """Parent's multi-year same-week seasonal median for stale targets."""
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
        return float(np.median(candidates))

    # Fallback: parent's one-year nearest 14-day analogue
    analogue_date = target_end_date - timedelta(days=364)
    analogue_ts = pd.Timestamp(analogue_date)
    dist_days = (history["date"] - analogue_ts).abs().dt.days
    min_dist_idx = dist_days.idxmin()
    min_dist = int(dist_days.loc[min_dist_idx])

    if min_dist <= 14:
        return float(history.loc[min_dist_idx, "admissions"])
    else:
        # Fallback 1: ISO week match in the analogue's ISO year
        iso_year, iso_week, _ = analogue_date.isocalendar()
        iso_cal = history["date"].dt.isocalendar()
        mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
        candidates2 = history.loc[mask, "admissions"]

        if len(candidates2) > 0:
            return float(candidates2.median())
        else:
            # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
            year = analogue_date.year
            nov_start = pd.Timestamp(year=year, month=11, day=1)
            jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
            mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
            candidates3 = history.loc[mask2, "admissions"]

            if len(candidates3) > 0:
                return float(candidates3.median())
            else:
                # Fallback 3: overall median
                return float(history["admissions"].median())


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
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    latest_history_date = history["date"].iloc[-1].to_pydatetime()
    gap = (target_end_date - latest_history_date).days

    if gap <= 60:
        # Short-lag branch: spike-capped persistence
        last_admissions = history["admissions"].iloc[-1]

        # Get last 4 values (or fewer if history has fewer rows, minimum 2)
        n = min(4, len(history))
        n = max(n, 2)
        last_n = history["admissions"].iloc[-n:]
        med4 = float(np.median(last_n))

        if len(history) < 2:
            # Fewer than 2 rows: use last_admissions directly
            if (
                pd.notna(last_admissions)
                and np.isfinite(last_admissions)
                and last_admissions >= 0
            ):
                forecast = float(last_admissions)
            else:
                forecast = 0.0
        elif (
            pd.notna(last_admissions)
            and np.isfinite(last_admissions)
            and last_admissions >= 0
        ):
            if last_admissions > 2.0 * med4:
                forecast = 2.0 * med4
            else:
                forecast = float(last_admissions)
        else:
            # If last_admissions is missing or nonfinite, use med4
            forecast = med4
    else:
        # Stale branch: multi-year same-week seasonal median
        forecast = stale_branch(history, target_end_date)

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
