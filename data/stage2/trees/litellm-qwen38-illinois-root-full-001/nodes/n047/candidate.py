#!/usr/bin/env python3
"""
Long-lag annual analogue scaled by current/prior tail ratio for weekly Illinois
influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch): Use pure persistence — the last observed
  admissions value as the forecast.
- If lag_days > 28 (long-lag branch):
  1. Compute base using annual-analogue logic: anchor = target_end_date - 364d,
     nearest within 7 days, else nearest within 14 days, else prior-year same-month
     median, else overall median. On ties choose the earlier date.
  2. Compute current_tail = last observed admissions.
  3. Compute prior_tail: observation nearest to (last_date - 364d) within 14 days,
     else the overall nearest if within 21 days, else None. On ties choose earlier date.
  4. Compute factor:
     - If prior_tail is None/non-finite/<=0: factor = 1.0
     - If current_tail is None/non-finite/<0: factor = 1.0
     - If current_tail == 0: factor = 0.75
     - Else: ratio = current_tail/prior_tail, factor = clip(ratio, 0.75, 1.25)
  5. forecast = base * factor, clamped to max(0, forecast).

Rationale: The prior-year analogue alone doesn't account for whether the current
season is stronger or weaker. The tail ratio (last observation vs. its prior-year
counterpart) captures this seasonal intensity shift and is clipped to limit
extrapolation risk.
"""

import json
import os
import numpy as np
import pandas as pd


def _nearest_with_tiebreak(dates, values, anchor, max_days):
    """Find the value of the observation nearest to anchor within max_days.
    On ties in absolute distance, choose the earlier date.
    Returns the value or None if no observation within max_days.
    """
    diffs = (dates - anchor).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    candidates = dates[mask]
    cand_vals = values[mask]
    cand_diffs = diffs[mask]
    min_diff = cand_diffs.min()
    tied = candidates[cand_diffs == min_diff]
    if len(tied) > 1:
        # Choose the earlier date
        best_date = tied.min()
    else:
        best_date = tied.iloc[0]
    # Find the value corresponding to best_date
    idx = dates[dates == best_date].index[0]
    return float(values.loc[idx])


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_admissions = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: pure persistence
            forecast = last_admissions
        else:
            # Long-lag branch: annual analogue scaled by tail ratio

            # Step 1: Compute base (annual analogue)
            anchor = target_end_date - pd.Timedelta(days=364)
            base = _nearest_with_tiebreak(df["date"], df["admissions"], anchor, 7)
            if base is None:
                base = _nearest_with_tiebreak(df["date"], df["admissions"], anchor, 14)
            if base is None:
                # Fallback: median of observations in the same month of the prior year
                target_month = target_end_date.month
                prior_year = target_end_date.year - 1
                month_mask = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prior_year
                )
                if month_mask.any():
                    base = float(df.loc[month_mask, "admissions"].median())
                else:
                    base = float(df["admissions"].median())

            # If base is None or non-finite, use overall median, else 0
            if base is None or not np.isfinite(base):
                base = float(df["admissions"].median())
                if not np.isfinite(base):
                    base = 0.0

            # Step 2: current_tail
            current_tail = last_admissions

            # Step 3: prior_tail
            prior_anchor = last_observed_date - pd.Timedelta(days=364)
            prior_tail = _nearest_with_tiebreak(
                df["date"], df["admissions"], prior_anchor, 14
            )
            if prior_tail is None:
                # Overall nearest, check if within 21 days
                all_diffs = (df["date"] - prior_anchor).abs()
                overall_nearest_idx = all_diffs.idxmin()
                if all_diffs.loc[overall_nearest_idx] <= pd.Timedelta(days=21):
                    prior_tail = float(df.loc[overall_nearest_idx, "admissions"])

            # Step 4: Compute factor
            if prior_tail is None or not np.isfinite(prior_tail) or prior_tail <= 0:
                factor = 1.0
            elif (
                current_tail is None
                or not np.isfinite(current_tail)
                or current_tail < 0
            ):
                factor = 1.0
            elif current_tail == 0:
                factor = 0.75
            else:
                ratio = current_tail / prior_tail
                factor = min(1.25, max(0.75, ratio))

            # Step 5: forecast
            forecast = base * factor

    # Clamp to nonnegative, handle non-finite
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
