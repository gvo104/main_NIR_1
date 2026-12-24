#!/usr/bin/env python3
"""
Long-lag prior-year target anchor with capped current-year scale for weekly
California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): use the last observation directly.
- Long-lag (gap > 28 days):
  1. target_anchor: the row closest to (target_end_date - 364 days) within 21 days.
     Fallback: mean of rows within 28 days of that date; median of last 4; last_val.
  2. current_anchor: the row closest to (last_date - 364 days) within 21 days.
     Ties broken by earlier date.
  3. scale = clip(last_val / current_anchor, 0.75, 1.25) if current_anchor
     exists and > 0, else 1.
  4. forecast = target_anchor * scale.
- Clip to >= 0, ensure finite.

This direction improves over the parent by incorporating a bounded current-year
scale factor when the gap is large. The parent used only the prior-year target
anchor (mean of ±14 days), which ignores that the current year may be running
above or below the prior year. The capped ratio adjusts for this without
overreacting over the multi-month horizon.

Control trace (n071):
  target_end_date=2024-11-16, last_date=2024-04-27, last_val=151, gap=203>28
  target_ref=2023-11-18 -> row 2023-11-18=360 -> target_anchor=360
  current_ref=2023-04-29 -> row 2023-04-29=26 -> current_anchor=26
  scale=clip(151/26, 0.75, 1.25)=1.25
  forecast=360*1.25=450.0  (matches expected check)
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Coerce admissions to float, drop nonfinite
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

    # Filter: keep rows with date <= issue_date
    if "issue_date" in task:
        issue_date = pd.Timestamp(task["issue_date"])
        df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        forecast = last_val
    else:
        # --- Long-lag branch ---

        # Step 1: target_anchor
        target_ref = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - target_ref).abs()
        mask_21 = date_diffs <= pd.Timedelta(days=21)

        if mask_21.any():
            candidates = df[mask_21]
            min_diff = (candidates["date"] - target_ref).abs().min()
            closest = candidates[(candidates["date"] - target_ref).abs() == min_diff]
            # Take the earliest date among ties
            target_anchor = float(closest.sort_values("date").iloc[0]["admissions"])
        else:
            # Fallback: mean of rows within 28 days of target_ref
            mask_28 = date_diffs <= pd.Timedelta(days=28)
            if mask_28.any():
                target_anchor = float(df.loc[mask_28, "admissions"].mean())
            else:
                n = len(df)
                if n >= 4:
                    target_anchor = float(df["admissions"].iloc[-4:].median())
                else:
                    target_anchor = last_val

        # Step 2: current_anchor
        current_ref = last_date - pd.Timedelta(days=364)
        date_diffs_curr = (df["date"] - current_ref).abs()
        mask_curr = date_diffs_curr <= pd.Timedelta(days=21)

        if mask_curr.any():
            candidates_curr = df[mask_curr]
            min_diff_curr = (candidates_curr["date"] - current_ref).abs().min()
            closest_curr = candidates_curr[
                (candidates_curr["date"] - current_ref).abs() == min_diff_curr
            ]
            # Ties choose the earlier date
            current_anchor = float(
                closest_curr.sort_values("date").iloc[0]["admissions"]
            )
        else:
            current_anchor = None

        # Step 3: scale
        if current_anchor is None or current_anchor <= 0:
            scale = 1.0
        else:
            scale = float(np.clip(last_val / current_anchor, 0.75, 1.25))

        # Step 4: forecast
        forecast = target_anchor * scale

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_val)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
