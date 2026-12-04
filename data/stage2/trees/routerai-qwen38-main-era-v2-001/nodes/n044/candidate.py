"""Improved seasonal-analog forecast with tight matching and seasonally-aware trend correction.

Improvements over parent:
1. Tight analog window (10 days, half-life 2 days) for precise seasonal matching
   instead of the parent's wider 28-day/7-day window.
2. Seasonally-aware trend correction: correction is only applied when recent
   observations are in a similar seasonal phase to the target (within 6 weeks
   of the annual cycle), preventing misleading corrections when the last
   observation is from a different part of the flu season.
3. Gap-adaptive blending: exponential smoothing for very short gaps, blend of
   seasonal analog and recent level for medium gaps, pure seasonal analog with
   trend for large gaps.
4. Safety: trend correction skipped when analog is very low (< 200) to avoid
   amplifying noise in the off-season.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def compute_analog(
    dates, values, target_date, weeks_back, window_days=10, half_life=2.0
):
    """Compute a tightly-weighted seasonal analog at `weeks_back` weeks before target."""
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    window = pd.Timedelta(days=window_days)
    mask = (dates >= analog_date - window) & (dates <= analog_date + window)

    if mask.sum() == 0:
        return None

    dist_days = np.abs(np.asarray((dates[mask] - analog_date).days, dtype=float))
    weights = np.power(0.5, dist_days / half_life)
    total_weight = float(weights.sum())

    if total_weight < 1e-10:
        return None

    return float(np.dot(values[mask], weights) / total_weight)


def seasonal_distance_weeks(d1, d2):
    """Distance between two dates in the annual cycle, in weeks."""
    doy1 = d1.dayofyear
    doy2 = d2.dayofyear
    diff = abs(doy1 - doy2)
    return min(diff, 364 - diff) / 7.0


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 1.5:
        # Very short gap: exponential smoothing on recent observations
        alpha = 0.50
        level = values[-1]
        for i in range(n - 2, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    elif gap_weeks <= 5.0:
        # Medium gap: blend seasonal analog with recent exponential level
        analogs = []
        for weeks_back in [52, 104]:
            val = compute_analog(dates, values, target_end_date, weeks_back)
            if val is not None:
                analogs.append((weeks_back, val))

        if analogs:
            recency_weights = [np.power(0.5, wb / 52.0) for wb, _ in analogs]
            total_w = sum(recency_weights)
            seasonal = (
                sum(w * v for w, (_, v) in zip(recency_weights, analogs)) / total_w
            )
        else:
            seasonal = values[-1]

        # Recent exponential level
        alpha = 0.40
        level = values[-1]
        for i in range(n - 2, max(n - 6, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level

        # Blend: seasonal weight increases with gap
        seasonal_weight = min(0.80, 0.40 + 0.10 * gap_weeks)
        prediction = seasonal_weight * seasonal + (1.0 - seasonal_weight) * level
    else:
        # Large gap: multi-year seasonal analog with seasonally-aware trend correction

        analogs = []
        for weeks_back in [52, 104, 156, 208]:
            val = compute_analog(dates, values, target_end_date, weeks_back)
            if val is not None:
                analogs.append((weeks_back, val))

        if not analogs:
            prediction = values[-1]
        else:
            recency_weights = [np.power(0.5, wb / 52.0) for wb, _ in analogs]
            total_w = sum(recency_weights)
            base = sum(w * v for w, (_, v) in zip(recency_weights, analogs)) / total_w

            # Seasonally-aware trend correction (only for meaningful values)
            if base > 200:
                recent_n = min(8, n)
                recent_dates = dates[-recent_n:]
                recent_vals = values[-recent_n:]

                weighted_ratios = []
                weights_sum = 0.0

                for i in range(recent_n):
                    rd = recent_dates[i]
                    rv = recent_vals[i]
                    ly_target = rd - pd.Timedelta(weeks=52)

                    dist = np.abs(np.asarray((dates - ly_target).days, dtype=float))
                    min_dist = float(dist.min())

                    if min_dist <= 7:
                        idx = int(np.argmin(dist))
                        ly_val = values[idx]
                        if ly_val > 50:
                            ratio = rv / ly_val
                            # Check seasonal relevance to target
                            sd = seasonal_distance_weeks(rd, target_end_date)
                            if sd < 6.0:
                                w = 1.0 / (1.0 + sd)
                                weighted_ratios.append((ratio, w))
                                weights_sum += w

                if weights_sum > 0:
                    weighted_ratio = (
                        sum(r * w for r, w in weighted_ratios) / weights_sum
                    )
                    correction = 1.0 + 0.30 * (weighted_ratio - 1.0)
                    correction = float(np.clip(correction, 0.70, 1.40))
                    prediction = base * correction
                else:
                    prediction = base
            else:
                prediction = base

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
