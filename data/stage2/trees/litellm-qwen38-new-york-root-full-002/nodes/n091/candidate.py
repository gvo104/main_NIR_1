"""
Ratio-scaled seasonal analogue for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Parse dates. Sort history by date.
2. Compute last_date, last_value from the final row. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21 (short-lag branch):
   a. Find A_target: closest history row to (target_end_date - 364 days) within ±3 days, else ±7 days. If none, A_target = None.
   b. Find A_base: closest history row to (last_date - 364 days) within ±3 days, else ±7 days. If none, A_base = None.
   c. If A_target is not None and A_base is not None and A_base > 0:
      ratio = A_target / A_base
      forecast = last_value * ratio
   d. Else (fallback to parent logic):
      If A_target is not None and last_value < 0.5 * A_target: forecast = max(last_value, 0.4 * A_target)
      Else: forecast = last_value
4. If gap_days > 21 (long-lag branch): collect values at target_end_date - 364*k for k=1,2,3 within ±3 days. If at least one found, forecast = median. Else forecast = median of all history.
5. Clip: forecast = max(0.0, forecast). Write {"prediction": forecast} to ./working/prediction.json.

Rationale: The ratio of last year's target-position value to last year's
same-position-as-last-observation value encodes the expected seasonal growth
rate. Multiplying the last observed value by this ratio scales it proportionally
to the seasonal progression, adapting to both strong and weak seasons without
a fixed floor. This is expected to improve over the parent's fixed 0.4 multiplier
by capturing the actual seasonal dynamics.

Deterministic, no learned parameters, < 1 second runtime.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, history_values, target_date, tol_days=3):
    """Find the value closest to target_date within tol_days. Returns None if not found."""
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=tol_days)
    if mask.any():
        idx = diffs[mask].idxmin()
        return float(history_values.loc[idx])
    return None


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = history["date"].iloc[-1]
    last_value = float(history["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Short-lag branch with ratio-scaled seasonal analogue
        # Find A_target: closest to (target_end_date - 364 days)
        analogue_target_date = target_end_date - pd.Timedelta(days=364)
        A_target = find_closest(
            history["date"], history["admissions"], analogue_target_date, tol_days=3
        )
        if A_target is None:
            A_target = find_closest(
                history["date"], history["admissions"], analogue_target_date, tol_days=7
            )

        # Find A_base: closest to (last_date - 364 days)
        analogue_base_date = last_date - pd.Timedelta(days=364)
        A_base = find_closest(
            history["date"], history["admissions"], analogue_base_date, tol_days=3
        )
        if A_base is None:
            A_base = find_closest(
                history["date"], history["admissions"], analogue_base_date, tol_days=7
            )

        if A_target is not None and A_base is not None and A_base > 0:
            ratio = A_target / A_base
            forecast = last_value * ratio
        else:
            # Fallback to parent logic
            if A_target is not None and last_value < 0.5 * A_target:
                forecast = max(last_value, 0.4 * A_target)
            else:
                forecast = last_value
    else:
        # Long-lag branch: multi-year seasonal median
        collected = []
        for k in range(1, 4):
            candidate_date = target_end_date - pd.Timedelta(days=364 * k)
            diffs = (history["date"] - candidate_date).abs()
            mask = diffs <= pd.Timedelta(days=3)
            if mask.any():
                collected.extend(history.loc[mask, "admissions"].tolist())

        if len(collected) >= 1:
            forecast = float(np.median(collected))
        else:
            forecast = float(history["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
