"""
Long-lag prior-year local weekly ensemble.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Let last_date, y_last = latest row in filtered history.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days > 28 (long-lag):
     a. candidate = target_end_date - 364 days.
     b. Select all rows within 7 days of candidate. If none, expand to 14 days.
     c. If still none, forecast = y_last.
     d. For selected rows, compute weight = 1/(1 + abs_days).
     e. If an exact date match exists, multiply its weight by 4.
     f. forecast = sum(weight * admissions) / sum(weight).
     g. If sum(weight) == 0 or nonfinite, forecast = y_last.
  7. If gap_days <= 28 (short-lag): preserve parent blend.
     a. candidate = target_end_date - 364 days.
     b. Find nearest row within 7 days of candidate.
     c. If found: forecast = 0.6 * y_last + 0.4 * prev_year_val.
     d. If not found: forecast = y_last.
  8. Clip to nonnegative finite and write prediction.json.

Applicability:
  The long-lag case occurs when the last published observation is far from the
  target date (e.g., > 28 days). In this case, the most recent observations
  are from a different season (e.g., spring) and are not representative of the
  target's seasonal state (e.g., fall/winter). The prior-year same-week anchor
  provides the correct seasonal context. Using a small inverse-distance-weighted
  window around that anchor reduces single-week noise while preserving the
  seasonal signal.

Control check:
  issue_date=2024-11-06, target_end_date=2024-11-16, last obs=2024-04-27 (2337).
  gap_days=203 > 28, candidate=2024-11-16-364d=2023-11-18.
  Row 2023-11-18 exists with admissions=3422 (exact match).
  Weight for exact match = 1/(1+0) * 4 = 4.
  If only this row is in the window: forecast = 4*3422/4 = 3422.
  Prediction is finite and nonnegative, y_last fallback not used.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days > 28:
            # Long-gap branch: inverse-distance-weighted window around prior-year anchor
            candidate = target_end_date - pd.Timedelta(days=364)

            # Compute absolute day differences for all rows
            abs_days = (df["date"] - candidate).dt.days.abs()

            # Select rows within 7 days
            mask_7 = abs_days <= 7
            selected = df[mask_7].copy()
            selected_abs = abs_days[mask_7].copy()

            # If none within 7 days, expand to 14 days
            if len(selected) == 0:
                mask_14 = abs_days <= 14
                selected = df[mask_14].copy()
                selected_abs = abs_days[mask_14].copy()

            if len(selected) == 0:
                # Fallback to y_last
                forecast = y_last
            else:
                # Compute weights: 1/(1 + abs_days)
                weights = 1.0 / (1.0 + selected_abs.values.astype(float))

                # If exact match exists, multiply its weight by 4
                exact_mask = (selected["date"] == candidate).values
                if exact_mask.any():
                    weights[exact_mask] *= 4.0

                total_weight = float(weights.sum())
                if total_weight == 0.0 or not np.isfinite(total_weight):
                    forecast = y_last
                else:
                    forecast = float(
                        np.sum(weights * selected["admissions"].values.astype(float))
                        / total_weight
                    )
        else:
            # Short-lag branch: blend of persistence and previous-year same-week
            candidate = target_end_date - pd.Timedelta(days=364)

            # Find nearest row within 7 days
            abs_days = (df["date"] - candidate).dt.days.abs()
            within_7 = abs_days <= 7

            if within_7.any():
                # Get the nearest row (smallest abs_days, then earliest date on ties)
                sub = df[within_7].copy()
                sub["abs_diff"] = abs_days[within_7].values
                sub = sub.sort_values(["abs_diff", "date"], ascending=[True, True])
                prev_year_val = float(sub["admissions"].iloc[0])
                forecast = 0.6 * y_last + 0.4 * prev_year_val
            else:
                forecast = y_last

    # Ensure finite and nonnegative
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
