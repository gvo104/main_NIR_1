"""
Short-lag phase-gated robust YoY ratio for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json; keep only rows with date <= issue_date.
  2. Compute swly_date = target_end_date - 364 days; find swly_value (closest row within 7 days).
  3. Compute trend_forecast and this_year_slope from the last min(6, n) rows (linear extrapolation).
  4. If lag_days > 60: use swly_value (or median of last min(4,n) if unavailable) and stop.
  5. For lag_days <= 60:
     a. If swly_value is None or <= 0: fall back to trend or median.
     b. Collect YoY ratios from the last min(6, n) observations: for each, find its
        counterpart at date-364 within 7 days; include v/last_year_value only when
        last_year_value > 0 and finite; cap each ratio at 4.0; weight by recency
        (oldest=1 through newest=m); compute weighted mean raw_ratio.
     c. If no valid ratio: use phase-adaptive blend.
     d. If valid ratio exists: estimate last_year_slope from the row closest to
        swly_date - 14 days (within 7 days); if absent, closest row before swly_date
        within 14 days; if absent, slope is missing.
     e. Phase gate: if both |this_year_slope| >= 3 and |last_year_slope| >= 3 and
        same sign: ratio_used = 1 + 0.7*(raw_ratio - 1), clipped to [0.25, 3.0],
        forecast = swly_value * ratio_used.
     f. If phase gate fails: phase-adaptive blend with weight 0.5 (missing/weak),
        0.6 (same sign), 0.4 (opposite); forecast = w*swly_value + (1-w)*max(0, trend).
  6. Clamp to nonnegative; replace NaN/inf with median of last min(4,n) or 0.

Deviation from parent:
  - Uses recency-weighted ratios (last 6 obs) instead of unweighted last-3 mean.
  - Adds a phase gate (slope magnitude and sign agreement) before applying the ratio.
  - Shrinks the ratio toward 1 via 1 + 0.7*(raw-1) to reduce variance.
  - Caps individual ratios at 4.0 to limit outlier influence.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_idx(history, target_date, tol_days=7):
    """Find the index of the closest row in history to target_date within tol_days.
    Returns None if no row is within tolerance."""
    if len(history) == 0:
        return None
    date_diffs = (history["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=tol_days):
        return min_diff_idx
    return None


def compute_trend(history, target_end_date):
    """Compute linear trend forecast from last min(6, n) observations, extrapolated to target_end_date.
    Returns (trend_forecast, slope)."""
    n = len(history)
    last_obs_value = float(history["admissions"].iloc[-1])
    n_use = min(6, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        return max(0.0, last_obs_value), 0.0

    y = recent["admissions"].values.astype(float)
    x = np.arange(n_use, dtype=float)

    x_mean = x.mean()
    y_mean = y.mean()
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y - y_mean))

    if Sxx == 0:
        b = 0.0
        a = y_mean
    else:
        b = Sxy / Sxx
        a = y_mean - b * x_mean

    weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
    trend_forecast = a + b * (n_use - 1 + weeks_ahead)
    trend_forecast = max(0.0, trend_forecast)
    return trend_forecast, b


def phase_adaptive_blend(
    history, target_end_date, swly_value, swly_idx, trend_forecast, this_year_slope
):
    """Phase-adaptive additive blend: weight based on slope agreement."""
    last_obs_date = history["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    if lag_days > 60:
        return swly_value

    last_year_slope = None
    swly_date = target_end_date - pd.Timedelta(days=364)

    # Find reference row for last_year_slope: closest to swly_date - 14 days within 7 days
    ref_target = swly_date - pd.Timedelta(days=14)
    ref_idx = find_closest_idx(history, ref_target, tol_days=7)

    if ref_idx is None:
        # Fallback: closest row before swly_date within 14 days
        before_mask = (history["date"] < swly_date) & (
            (swly_date - history["date"]) <= pd.Timedelta(days=14)
        )
        if before_mask.any():
            candidates = history[before_mask]
            date_diffs = (swly_date - candidates["date"]).abs()
            ref_idx = date_diffs.idxmin()

    if ref_idx is not None:
        ref_date = history.loc[ref_idx, "date"]
        ref_value = float(history.loc[ref_idx, "admissions"])
        weeks_between = abs((swly_date - ref_date).days) / 7.0
        if weeks_between > 0:
            last_year_slope = (swly_value - ref_value) / weeks_between

    if last_year_slope is None or abs(last_year_slope) < 3 or abs(this_year_slope) < 3:
        weight = 0.5
    elif np.sign(last_year_slope) == np.sign(this_year_slope):
        weight = 0.6
    else:
        weight = 0.4

    return weight * swly_value + (1 - weight) * max(0.0, trend_forecast)


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"]).reset_index(
        drop=True
    )
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Keep only rows with date <= issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)

    # Fallback value: median of last min(4, n) values or 0
    if n >= 1:
        fallback_val = float(history["admissions"].iloc[-min(4, n) :].median())
    else:
        fallback_val = 0.0

    if n == 0:
        forecast = 0.0
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])
    lag_days = (target_end_date - last_obs_date).days

    # Step 1: Find SWLY value
    swly_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest_idx(history, swly_date, tol_days=7)

    if swly_idx is not None:
        swly_value = float(history.loc[swly_idx, "admissions"])
    else:
        swly_value = None

    # Step 2: Compute trend forecast
    trend_forecast, this_year_slope = compute_trend(history, target_end_date)

    # Step 3: Long-lag shortcut
    if lag_days > 60:
        if swly_value is not None and np.isfinite(swly_value):
            forecast = swly_value
        else:
            forecast = fallback_val
        forecast = max(0.0, float(forecast))
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 4: Short-lag path (lag_days <= 60)
    if swly_value is None or swly_value <= 0:
        if n >= 3:
            forecast = trend_forecast
        else:
            forecast = fallback_val
        forecast = max(0.0, float(forecast))
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 5: Collect YoY ratios from last min(6, n) observations
    n_ratios = min(6, n)
    recent_rows = history.iloc[-n_ratios:].reset_index(drop=True)
    ratios = []
    weights = []

    for i in range(n_ratios):
        obs_date = recent_rows.loc[i, "date"]
        obs_value = float(recent_rows.loc[i, "admissions"])
        counterpart_date = obs_date - pd.Timedelta(days=364)
        counterpart_idx = find_closest_idx(history, counterpart_date, tol_days=7)
        if counterpart_idx is not None:
            last_year_value = float(history.loc[counterpart_idx, "admissions"])
            if last_year_value > 0 and np.isfinite(last_year_value):
                ratio = obs_value / last_year_value
                ratio = min(ratio, 4.0)  # cap at 4.0
                if np.isfinite(ratio):
                    ratios.append(ratio)
                    weights.append(i + 1)  # oldest=1, newest=n_ratios

    if len(ratios) == 0:
        # No valid ratios: phase-adaptive blend
        forecast = phase_adaptive_blend(
            history,
            target_end_date,
            swly_value,
            swly_idx,
            trend_forecast,
            this_year_slope,
        )
    else:
        # Weighted mean ratio
        w = np.array(weights, dtype=float)
        r = np.array(ratios, dtype=float)
        raw_ratio = float(np.sum(w * r) / np.sum(w))

        # Estimate last_year_slope
        last_year_slope = None
        ref_target = swly_date - pd.Timedelta(days=14)
        ref_idx = find_closest_idx(history, ref_target, tol_days=7)

        if ref_idx is None:
            # Fallback: closest row before swly_date within 14 days
            before_mask = (history["date"] < swly_date) & (
                (swly_date - history["date"]) <= pd.Timedelta(days=14)
            )
            if before_mask.any():
                candidates = history[before_mask]
                date_diffs = (swly_date - candidates["date"]).abs()
                ref_idx = date_diffs.idxmin()

        if ref_idx is not None:
            ref_date = history.loc[ref_idx, "date"]
            ref_value = float(history.loc[ref_idx, "admissions"])
            weeks_between = abs((swly_date - ref_date).days) / 7.0
            if weeks_between > 0:
                last_year_slope = (swly_value - ref_value) / weeks_between

        # Phase gate
        gate_passes = (
            last_year_slope is not None
            and abs(this_year_slope) >= 3
            and abs(last_year_slope) >= 3
            and np.sign(this_year_slope) == np.sign(last_year_slope)
        )

        if gate_passes:
            ratio_used = 1.0 + 0.7 * (raw_ratio - 1.0)
            ratio_used = max(0.25, min(3.0, ratio_used))
            forecast = swly_value * ratio_used
        else:
            # Phase-adaptive blend
            if (
                last_year_slope is None
                or abs(last_year_slope) < 3
                or abs(this_year_slope) < 3
            ):
                weight = 0.5
            elif np.sign(last_year_slope) == np.sign(this_year_slope):
                weight = 0.6
            else:
                weight = 0.4
            forecast = weight * swly_value + (1 - weight) * max(0.0, trend_forecast)

    # Step 6: Final validation and clamping
    if not np.isfinite(forecast) or np.isnan(forecast):
        forecast = fallback_val
    forecast = max(0.0, float(forecast))

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
