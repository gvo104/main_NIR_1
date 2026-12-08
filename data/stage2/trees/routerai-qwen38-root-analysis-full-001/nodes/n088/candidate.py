"""
Season-level ratio scaling for long-lag origins with damped momentum blend for short-lag.

Mechanism:
  1. Read task.json and history.csv. Filter to rows with finite admissions
     and date <= min(issue_date, target_end_date). Sort by date.
  2. If no valid rows, write 0.0.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. If lag_days <= 28 (short-lag branch):
     a. Seasonal component: prior-year target week scaled by last_val/prior-year ref week,
        clipped to [0.25, 4.0].
     b. Momentum component: damped growth extrapolation.
     c. pred = 0.7 * seasonal + 0.3 * momentum.
  5. If lag_days > 28 (long-lag branch):
     a. prior_year_target = nearest_value(target_end_date - 364d, max_gap=14).
     b. Current season window: last 16 weeks (112 days) from last_date.
        current_peak = max(values in window).
     c. Prior-year window: same window shifted back 364 days, search ± 7 days.
        prior_peak = max(values in that range).
     d. ratio = clip(current_peak / prior_peak, 0.5, 2.0).
        forecast = prior_year_target * ratio.
     e. Fallbacks: if < 4 obs in 16-week window, widen to 24 weeks;
        if still insufficient or prior_peak invalid, use prior_year_target;
        if prior_year_target is None, use last_val.
  6. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale: For the 7 long-lag origins (161-203 day gap), the current season's peak
intensity relative to the prior year's peak provides a useful multiplicative correction
to the raw prior-year target value. When the current season is stronger, the uncorrected
prior-year value under-predicts. The clipped season-level ratio should reduce MAE on
these origins without affecting the 28 short-lag origins.

Deviation: None from the specified direction. The short-lag branch is preserved
unchanged from the parent implementation.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap_days=14):
    """Find the value closest in calendar date to target_date.
    Returns the value if within max_gap_days, else None."""
    if len(dates) == 0:
        return None

    dt_array = np.array(dates, dtype="datetime64[ns]")
    target = np.datetime64(target_date)

    idx = np.searchsorted(dt_array, target)

    candidates = []
    if idx > 0:
        candidates.append(idx - 1)
    if idx < len(dt_array):
        candidates.append(idx)

    if not candidates:
        return None

    best_idx = min(candidates, key=lambda i: abs(dt_array[i] - target))
    gap_days = abs(dt_array[best_idx] - target) / np.timedelta64(1, "D")

    if gap_days <= max_gap_days:
        return values[best_idx]
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    upper_bound = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[df["admissions"].notna()]
    df = df[df["date"] <= upper_bound]
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].astype(float).tolist()
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]
    lag_days = (target_end_date - last_date).days

    prediction = None

    if lag_days <= 28:
        # Short-lag branch: blend seasonal ratio with damped momentum
        target_prior = target_end_date - pd.Timedelta(days=364)
        ref_prior = last_date - pd.Timedelta(days=364)

        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        rp = nearest_value(dates, values, ref_prior, max_gap_days=14)

        # Seasonal component
        if tp is not None and rp is not None and rp > 0 and np.isfinite(last_val):
            scale = last_val / rp
            scale = float(np.clip(scale, 0.25, 4.0))
            seasonal_pred = tp * scale
        else:
            seasonal_pred = tp if tp is not None else last_val

        # Momentum component
        if n >= 2 and values[-2] > 0 and np.isfinite(values[-2]):
            prev_val = values[-2]
            growth = last_val / prev_val
            damped_growth = 0.5 * (growth - 1.0)
            weeks_ahead = lag_days / 7.0
            momentum_pred = last_val * (1.0 + damped_growth) ** weeks_ahead
        else:
            momentum_pred = last_val

        # Blend
        if np.isfinite(seasonal_pred) and np.isfinite(momentum_pred):
            prediction = 0.7 * seasonal_pred + 0.3 * momentum_pred
        elif np.isfinite(seasonal_pred):
            prediction = seasonal_pred
        else:
            prediction = last_val

    else:
        # Long-lag branch: season-level ratio scaling
        target_prior = target_end_date - pd.Timedelta(days=364)
        prior_year_target = nearest_value(dates, values, target_prior, max_gap_days=14)

        # Determine current season window: last 16 weeks (112 days) from last_date
        window_weeks = 16
        window_days = window_weeks * 7  # 112 days
        window_start = last_date - pd.Timedelta(days=window_days)
        window_end = last_date

        # Get values in current window
        mask_current = (pd.Series(dates) >= window_start) & (
            pd.Series(dates) <= window_end
        )
        current_values = [
            v for d, v in zip(dates, values) if window_start <= d <= window_end
        ]

        # Fallback: widen to 24 weeks if < 4 observations
        if len(current_values) < 4:
            window_weeks = 24
            window_days = window_weeks * 7  # 168 days
            window_start = last_date - pd.Timedelta(days=window_days)
            window_end = last_date
            current_values = [
                v for d, v in zip(dates, values) if window_start <= d <= window_end
            ]

        # Determine prior-year window: same window shifted back 364 days
        prior_window_start = window_start - pd.Timedelta(days=364)
        prior_window_end = window_end - pd.Timedelta(days=364)

        # Search range with ± 7 days tolerance
        search_start = prior_window_start - pd.Timedelta(days=7)
        search_end = prior_window_end + pd.Timedelta(days=7)

        prior_values = [
            v for d, v in zip(dates, values) if search_start <= d <= search_end
        ]

        # Compute peaks
        current_peak = max(current_values) if current_values else None
        prior_peak = max(prior_values) if prior_values else None

        # Apply ratio
        if (
            prior_year_target is not None
            and current_peak is not None
            and prior_peak is not None
            and prior_peak > 0
            and np.isfinite(current_peak)
        ):
            ratio = current_peak / prior_peak
            ratio = float(np.clip(ratio, 0.5, 2.0))
            prediction = prior_year_target * ratio
        elif prior_year_target is not None:
            prediction = prior_year_target
        else:
            prediction = last_val

    # Final validation and clamping
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        if np.isfinite(last_val) and last_val >= 0:
            prediction = last_val
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(prediction, 2)}, f)


if __name__ == "__main__":
    main()
