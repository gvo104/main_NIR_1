"""
Smoothed year-over-year ratio for forecasting weekly New York influenza
hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21 (short-lag branch):
     a. Build a date→admissions dict for O(1) lookup.
     b. For each observation in the last 30 observations of history,
        compute d_prior = d - 364 days. If d_prior exists in the dict
        and admissions[d_prior] > 0: record ratio = admissions[d] / admissions[d_prior].
     c. Sort ratios by date.
     d. If no ratios: fallback to persistence (last_val).
     e. Apply exponential smoothing with alpha=0.3:
        s_1 = r_1; s_t = 0.3*r_t + 0.7*s_{t-1}
     f. forecast = last_val * clamp(s_T, 0.1, 5.0)
  4. If lag > 21 (long-lag branch):
     a. analogue_date = target_end_date - 364 days. Find closest row within 7 days.
     b. If not found: median of all admissions.
  5. Clamp to nonnegative; replace non-finite with 0.

Applicability: Works for all 35 rolling origins. The smoothed YoY ratio
captures the evolving seasonal relationship between current and prior year,
reducing variance compared to a single-point ratio while being more
seasonally aware than Holt's method. For influenza data with strong
annual seasonality, the ratio of current-season to prior-season values
is a natural and robust predictor.

Deviations: None. Implements planner direction n031-d001 exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_closest(history, target_ts, tol_days=7):
    """Return the admissions value at the row closest to target_ts within tol_days, or None."""
    if history.empty:
        return None
    diff = (history["date"] - target_ts).abs()
    mask = diff <= pd.Timedelta(days=tol_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(history.loc[closest_idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Keep only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if history.empty:
        prediction = 0.0
    else:
        history_sorted = history.sort_values("date").reset_index(drop=True)
        last_date = history_sorted["date"].iloc[-1]
        last_val = float(history_sorted["admissions"].iloc[-1])
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: Smoothed YoY ratio
            # Build date -> admissions dict for O(1) lookup
            date_to_adm = {}
            for i in range(len(history_sorted)):
                date_to_adm[history_sorted["date"].iloc[i]] = float(
                    history_sorted["admissions"].iloc[i]
                )

            # Last 30 observations
            n_recent = min(30, len(history_sorted))
            recent = history_sorted.tail(n_recent)

            ratios = []
            for i in range(len(recent)):
                d = recent["date"].iloc[i]
                d_prior = d - pd.Timedelta(days=364)
                if d_prior in date_to_adm:
                    prior_val = date_to_adm[d_prior]
                    if prior_val > 0:
                        ratio = float(recent["admissions"].iloc[i]) / prior_val
                        ratios.append((d, ratio))

            if not ratios:
                # Fallback to persistence
                prediction = last_val
            else:
                # Sort by date (already sorted since recent is from sorted history)
                ratios.sort(key=lambda x: x[0])

                # Exponential smoothing with alpha=0.3
                alpha = 0.3
                s = ratios[0][1]
                for i in range(1, len(ratios)):
                    s = alpha * ratios[i][1] + (1.0 - alpha) * s

                # Clamp smoothed ratio to [0.1, 5.0]
                s_clamped = max(0.1, min(5.0, s))
                prediction = last_val * s_clamped
        else:
            # Long-lag branch: seasonal naive
            analogue_date = target_end_date - pd.Timedelta(days=364)
            prediction = _find_closest(history_sorted, analogue_date, tol_days=7)
            if prediction is None:
                prediction = float(history_sorted["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
