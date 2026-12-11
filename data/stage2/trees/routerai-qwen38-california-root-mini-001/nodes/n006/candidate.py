"""
Previous-year same-week anchor forecaster for weekly California influenza hospital admissions.

Mechanism:
  - If the lead time (target_end_date minus last observed date) is <= 28 days,
    use the last observed value directly (persistence / short-lag regime).
  - Otherwise, form two previous-year anchors at target_end_date - 364 days and
    target_end_date - 371 days (accounting for the Saturday weekly cadence).
    For each anchor, find the released history row with the smallest absolute
    calendar distance. Among the two candidates, select the one with the smaller
    gap; break ties by later date. If the selected gap is <= 28 days, use that
    row's admissions as the forecast. Otherwise, fall back to the last observed
    value.

Rationale:
  When the target is far beyond the last released week (e.g., 161-203 day lag),
  the last observation is in the wrong season (spring) and repeating it is poor.
  The previous-year same-week observation captures the seasonal intensity of the
  target week and should reduce MAE on those stale-origin forecasts while short-lag
  origins retain persistence.

Applicability: Any non-empty history with at least one dated observation.
Fallback: If history is empty or unreadable, output 0.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    os.makedirs("./working", exist_ok=True)

    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    try:
        df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    except Exception:
        prediction = 0.0
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    if df.empty:
        prediction = 0.0
    else:
        # Sort by date for deterministic behavior
        df = df.sort_values("date").reset_index(drop=True)

        # Last observation
        last_idx = df["date"].idxmax()
        last_date = df.loc[last_idx, "date"]
        last_val = float(df.loc[last_idx, "admissions"])

        # Lead time in days
        lead = (target_end_date - last_date).days

        if lead <= 28:
            # Short-lag regime: persistence
            prediction = last_val
        else:
            # Long-lag regime: previous-year same-week anchor
            anchor1 = target_end_date - pd.Timedelta(days=364)
            anchor2 = target_end_date - pd.Timedelta(days=371)

            best_gap = float("inf")
            best_date = None
            best_val = None

            for anchor in [anchor1, anchor2]:
                gaps = (df["date"] - anchor).abs()
                min_idx = gaps.idxmin()
                min_gap = gaps.iloc[min_idx]
                row_date = df.loc[min_idx, "date"]
                row_val = float(df.loc[min_idx, "admissions"])

                # Choose smaller gap; tie-break by later date
                if min_gap < best_gap or (
                    min_gap == best_gap
                    and best_date is not None
                    and row_date > best_date
                ):
                    best_gap = min_gap
                    best_date = row_date
                    best_val = row_val

            # Accept if gap <= 28 days, else fallback
            if best_gap <= 28:
                prediction = best_val
            else:
                prediction = last_val

    # Coerce to float, handle NaN, ensure nonnegative
    prediction = float(prediction)
    if np.isnan(prediction) or prediction < 0:
        prediction = 0.0

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
