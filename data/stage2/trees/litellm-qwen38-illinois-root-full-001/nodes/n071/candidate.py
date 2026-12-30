"""
Long-gap calendar seasonal anchor for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate keeping last.
  - Compute base forecast: seasonal HW when reindexed grid length >= 105, otherwise damped trend; fallback last value.
  - Compute gap_days = (target_end_date - last_date).days.
  - If gap_days >= 140 (long-gap branch):
    - For offsets 364, 728, 1092 days, compute candidate = target_end_date - offset.
    - In the dated history, find exact candidate date; if not found, find nearest date within 7 days (ties broken toward earlier date).
    - Collect found admissions values.
    - If at least one prior value exists, anchor = median(values); otherwise anchor = None.
    - Compute adjustment: if last_date - 364 has a found prior in history (within 7 days), adj = 0.10 * (last_value - prior_last), clipped to [-0.25*anchor, 0.25*anchor] when anchor > 0; else adj = 0.
    - If anchor is finite, forecast = anchor + adj; else forecast = base.
    - If forecast is not finite, use base, then last value.
  - If gap_days < 140: use base forecast.
  - Clamp to finite nonnegative and write prediction.json.

Applicability:
  - For long-lag origins (gap >= 140 days, i.e., 20+ weeks), the 52-week flu cycle is more
    informative than extrapolating a damped trend many weeks forward. Anchoring on the same
    week in prior years should lower long-horizon MAE.
  - For short-lag origins (gap < 140 days), the parent's HW/damped-trend approach is used.

Deviation from planner:
  - None. The implementation follows the planner's instructions directly.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_value_near_date(history, target_date, max_days=7):
    """Find the admissions value at target_date or nearest within max_days. Ties earlier. Returns float or None."""
    # Exact match
    exact = history[history["date"] == target_date]
    if len(exact) > 0:
        return float(exact["admissions"].iloc[0])

    # Nearest within max_days
    diff = (history["date"] - target_date).abs()
    within = history[diff <= pd.Timedelta(days=max_days)]
    if len(within) == 0:
        return None

    # Among candidates, find closest; ties broken toward earlier
    within = within.copy()
    within["abs_diff"] = (within["date"] - target_date).abs()
    min_diff = within["abs_diff"].min()
    tied = within[within["abs_diff"] == min_diff]
    earliest = tied["date"].min()
    result = within[within["date"] == earliest]
    return float(result["admissions"].iloc[0])


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Compute forecast horizon in weeks
    steps = (target_end_date - last_obs_date).days // 7

    if steps <= 0:
        forecast = last_obs_value
    else:
        # Reindex to complete weekly Saturday grid to handle missing weeks
        first_date = history["date"].iloc[0]
        full_range = pd.date_range(start=first_date, end=last_obs_date, freq="W-SAT")
        series = history.set_index("date")["admissions"].reindex(full_range)
        series = series.interpolate(method="linear", limit_direction="both")
        series = series.ffill()

        y = series.values.astype(float)
        n_obs = len(y)

        base = None

        # Primary: Holt-Winters additive seasonal model (needs >= 2 full seasons)
        if n_obs >= 105:
            try:
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fit = model.fit()
                fc = fit.forecast(steps)
                base = float(fc[-1])
            except Exception:
                base = None

        # Fallback: damped trend model
        if base is None:
            try:
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                fc = fit.forecast(steps)
                base = float(fc[-1])
            except Exception:
                base = last_obs_value

        # Long-gap calendar seasonal anchor
        gap_days = (target_end_date - last_obs_date).days

        if gap_days >= 140:
            # For offsets 364, 728, 1092 days
            offsets = [364, 728, 1092]
            found_values = []

            for offset in offsets:
                candidate = target_end_date - pd.Timedelta(days=offset)
                val = find_value_near_date(history, candidate, max_days=7)
                if val is not None:
                    found_values.append(val)

            anchor = None
            if len(found_values) >= 1:
                anchor = float(np.median(found_values))

            # Compute adjustment
            adj = 0.0
            if anchor is not None and np.isfinite(anchor):
                # Check if last_date - 364 has a found prior
                prior_last_date = last_obs_date - pd.Timedelta(days=364)
                prior_last_val = find_value_near_date(
                    history, prior_last_date, max_days=7
                )
                if prior_last_val is not None:
                    adj = 0.10 * (last_obs_value - prior_last_val)
                    if anchor > 0:
                        adj = max(-0.25 * anchor, min(0.25 * anchor, adj))
                    else:
                        adj = 0.0

            if anchor is not None and np.isfinite(anchor):
                forecast = anchor + adj
            else:
                forecast = base

            if not np.isfinite(forecast):
                forecast = base
                if not np.isfinite(forecast):
                    forecast = last_obs_value
        else:
            forecast = base

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
