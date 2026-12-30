#!/usr/bin/env python3
"""
Window-smoothed multiplicative seasonal analogue for weekly Texas influenza hospital admissions.

Mechanism:
- Compute target_anchor_value: for each offset in (365, 364, 366), compute
  anchor_date = target_end_date - offset, collect all observations within ±7 days
  of anchor_date, and return their mean. Use the first offset that yields ≥1 observation.
- Compute recent_anchor_value: same procedure with base_date = last_date in history.
- Multiplicative seasonal prediction: latest_admission * (target_anchor_value / recent_anchor_value).
  This captures the prior-year week-over-week change as a multiplicative ratio.
- Fallbacks:
  * If recent_anchor_value == 0 (division undefined): use target_anchor_value if > 0, else latest.
  * If latest == 0 but both anchors valid with target > 0: use target_anchor_value.
  * If only target_anchor exists: use target_anchor_value when latest == 0, else latest.
  * If neither anchor exists: use latest if present, else median of all admissions.
- Clip final prediction to 0.

Deviation from parent: Instead of using a single nearest observation as the anchor value,
we average all observations within a ±7-day window around the anchor date. With weekly
Saturday data and no gaps >7 days, this typically averages 2 consecutive weeks, reducing
sensitivity to single-week reporting anomalies (holidays, one-week spikes) while preserving
the multiplicative seasonal ratio structure.

Control check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, latest=182
  target_anchor: 2024-11-23 - 365d = 2023-11-23 -> window [2023-11-16, 2023-11-30]
    includes 2023-11-18 and 2023-11-25 (534); if sole obs, smoothed = 534
  recent_anchor: 2024-11-09 - 365d = 2023-11-09 -> window [2023-11-02, 2023-11-16]
    includes 2023-11-04 and 2023-11-11 (427); if sole obs, smoothed = 427
  If sole observations: prediction = 182 * 534/427 ≈ 227.61 (matches parent)
  With both observations present: prediction = 182 * mean(window_t) / mean(window_r)
"""

import json
import os
import numpy as np
import pandas as pd


def find_window_mean(df, base_date):
    """Try offsets 365, 364, 366. For each, collect all rows within ±7 days of
    (base_date - offset) and return their mean. Returns None if no offset yields
    any observations."""
    for offset in (365, 364, 366):
        anchor_date = base_date - pd.Timedelta(days=offset)
        mask = (df["date"] - anchor_date).abs() <= pd.Timedelta(days=7)
        window = df.loc[mask]
        if not window.empty:
            return float(window["admissions"].mean())
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    # Safety: only use observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Find target_anchor_value: mean of observations near target_end_date - ~365 days
        target_anchor_value = find_window_mean(df, target_end_date)
        # Find recent_anchor_value: mean of observations near last_date - ~365 days
        recent_anchor_value = find_window_mean(df, last_date)

        if target_anchor_value is not None and recent_anchor_value is not None:
            if recent_anchor_value > 0:
                if latest_admission > 0 and target_anchor_value > 0:
                    # Main multiplicative branch
                    prediction = (
                        latest_admission * target_anchor_value / recent_anchor_value
                    )
                elif target_anchor_value > 0:
                    # latest == 0 but prior-year target week had activity
                    prediction = target_anchor_value
                else:
                    # target_anchor_value == 0
                    prediction = latest_admission
            else:
                # recent_anchor_value == 0, cannot form ratio
                if target_anchor_value > 0:
                    prediction = target_anchor_value
                else:
                    prediction = latest_admission
        elif target_anchor_value is not None:
            if latest_admission == 0 and target_anchor_value > 0:
                prediction = target_anchor_value
            else:
                prediction = latest_admission
        elif recent_anchor_value is not None:
            prediction = latest_admission
        else:
            prediction = float(df["admissions"].median())

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
