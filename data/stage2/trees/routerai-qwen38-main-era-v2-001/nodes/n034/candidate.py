"""Improved seasonal-analog forecast with robust multi-year trend estimation.

Key improvements over parent:
1. Trend estimation uses ALL available YoY ratios with exponential decay (half-life 12 weeks),
   providing a more stable trend factor than the parent's last-8-weeks-only approach.
2. Wider analog window (±4 weeks) with Gaussian decay (sigma=10) for more robust seasonal estimates.
3. Three-year analog blending (52w, 104w, 156w) with recency-weighted averaging.
4. Moderate gap (2-8 weeks) handled by blending seasonal analog with recent level.
5. Slightly wider trend clip [0.7, 1.35] to capture stronger inter-year trends.
6. Gaussian-weighted prior value matching for more accurate ratio computation.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def get_analog(dates, values, target_date, window_days=28, sigma=10.0, min_obs=1):
    """Get Gaussian-weighted seasonal analog around target_date."""
    mask = (dates >= target_date - pd.Timedelta(days=window_days)) & (
        dates <= target_date + pd.Timedelta(days=window_days)
    )
    if mask.sum() < min_obs:
        return None
    timedeltas = dates[mask] - target_date
    distances = np.abs(timedeltas.days).astype(float)
    weights = np.exp(-distances / sigma)
    return float(np.average(values[mask], weights=weights))


def compute_trend_factor(dates, values, n, half_life_weeks=12.0):
    """Compute trend factor using ALL available YoY ratios with exponential decay."""
    ratios = []
    ratio_weights = []

    for i in range(n):
        obs_date = dates[i]
        prior_target = obs_date - pd.Timedelta(weeks=52)
        prior_mask = (dates >= prior_target - pd.Timedelta(days=14)) & (
            dates <= prior_target + pd.Timedelta(days=14)
        )
        if prior_mask.sum() >= 1:
            prior_vals = values[prior_mask]
            prior_distances = np.abs((dates[prior_mask] - prior_target).days).astype(
                float
            )
            prior_weights = np.exp(-prior_distances / 10.0)
            prior_val = float(np.average(prior_vals, weights=prior_weights))

            if prior_val > 50 and values[i] > 50:
                ratio = values[i] / prior_val
                age_weeks = (n - 1 - i) * 7.0
                recency_w = np.exp(-age_weeks / (half_life_weeks * 7.0))
                ratios.append(ratio)
                ratio_weights.append(recency_w)

    if len(ratios) < 3:
        return None

    log_ratios = np.log(np.array(ratios))
    ratio_weights_arr = np.array(ratio_weights)
    total_rw = ratio_weights_arr.sum()
    if total_rw <= 0:
        return None

    weighted_log_ratio = np.average(log_ratios, weights=ratio_weights_arr)
    trend_factor = float(np.exp(weighted_log_ratio))
    return trend_factor


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(history["date"])
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    # Recent level estimate via exponential smoothing
    alpha = 0.35
    level = values[-1]
    for i in range(n - 1, max(n - 12, -1), -1):
        level = alpha * values[i] + (1 - alpha) * level
    recent_level = level

    if gap_weeks <= 2.0:
        # Short gap: primarily recent level with seasonal correction
        seasonal_est = get_analog(
            dates, values, target_end_date - pd.Timedelta(weeks=52)
        )
        if seasonal_est is not None and seasonal_est > 0:
            prediction = 0.65 * recent_level + 0.35 * seasonal_est
        else:
            prediction = recent_level
    elif gap_weeks <= 8.0:
        # Moderate gap: blend seasonal analog with recent level
        seasonal_est = get_analog(
            dates, values, target_end_date - pd.Timedelta(weeks=52)
        )
        if seasonal_est is not None and seasonal_est > 0:
            w_seasonal = min(0.85, 0.45 + 0.06 * (gap_weeks - 2.0))
            w_recent = 1.0 - w_seasonal
            base = w_seasonal * seasonal_est + w_recent * recent_level
            # Apply trend adjustment
            tf = compute_trend_factor(dates, values, n)
            if tf is not None:
                tf = float(np.clip(tf, 0.75, 1.30))
                prediction = base * tf
            else:
                prediction = base
        else:
            prediction = recent_level
    else:
        # Large gap: multi-year seasonal analog with trend adjustment
        analogs = {}
        for weeks_back in [52, 104, 156]:
            target_date = target_end_date - pd.Timedelta(weeks=weeks_back)
            est = get_analog(dates, values, target_date)
            if est is not None:
                analogs[weeks_back] = est

        if not analogs:
            prediction = recent_level
        else:
            # Blend analogs with recency weighting (closer years get more weight)
            total_weight = 0.0
            seasonal_estimate = 0.0
            for wk, est in analogs.items():
                w = 1.0 / (1.0 + 0.35 * (wk - 52) / 52.0)
                seasonal_estimate += w * est
                total_weight += w
            seasonal_estimate /= total_weight

            # Apply trend adjustment
            tf = compute_trend_factor(dates, values, n)
            if tf is not None:
                tf = float(np.clip(tf, 0.7, 1.35))
                prediction = seasonal_estimate * tf
            else:
                prediction = seasonal_estimate

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
