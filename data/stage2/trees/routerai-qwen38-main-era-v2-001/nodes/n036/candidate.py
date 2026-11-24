"""Improved multi-year seasonal analog forecasting with:
1. Multi-year seasonal analog (52w, 104w, 156w, 208w) using a tighter ±3-week
   window (sigma=14) and exponential recency weighting for more precise,
   robust seasonal estimates.
2. Robust YoY trend factor computed from all available year-over-year pairs,
   filtered to observations near the target's seasonal position and weighted
   by proximity for maximum relevance.
3. Smooth gap-based blending: recent level dominates for short gaps, seasonal
   analog with trend dominates for large gaps.
4. Adaptive trend clipping: tighter bounds for low-magnitude periods to avoid
   amplifying noise in off-season forecasts.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def weighted_seasonal_value(dates, values, target, window_days=21, sigma=14.0):
    """Compute a weighted seasonal value around target date with tight decay."""
    mask = (dates >= target - pd.Timedelta(days=window_days)) & (
        dates <= target + pd.Timedelta(days=window_days)
    )
    count = int(mask.sum())
    if count == 0:
        return None, 0.0
    dist = np.abs((dates[mask] - target).days)
    weights = np.exp(-dist / sigma)
    val = float(np.average(values[mask], weights=weights))
    confidence = min(count, 4) / 4.0
    return val, confidence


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

    # --- Multi-year seasonal analog ---
    seasonal_analog = None
    total_weight = 0.0

    for weeks_back in [52, 104, 156, 208]:
        target = target_end_date - pd.Timedelta(weeks=weeks_back)
        val, conf = weighted_seasonal_value(dates, values, target)
        if val is not None:
            recency = np.exp(-weeks_back / 156.0)
            w = recency * conf
            if seasonal_analog is None:
                seasonal_analog = val
                total_weight = w
            else:
                seasonal_analog = (seasonal_analog * total_weight + val * w) / (
                    total_weight + w
                )
                total_weight += w

    if seasonal_analog is None:
        seasonal_analog = float(np.median(values[-min(12, n) :]))
        total_weight = 0.0

    # --- Trend factor (YoY ratio, proximity-weighted) ---
    ratios = []
    ratio_weights = []
    target_season_ref = target_end_date - pd.Timedelta(weeks=52)

    for i in range(n):
        obs_date = dates[i]
        # Only consider observations near the target's seasonal position (±12 weeks)
        offset_days = abs((obs_date - target_season_ref).days)
        if offset_days > 84:
            continue

        prior_target = obs_date - pd.Timedelta(weeks=52)
        prior_mask = (dates >= prior_target - pd.Timedelta(days=14)) & (
            dates <= prior_target + pd.Timedelta(days=14)
        )
        if prior_mask.sum() >= 1:
            prior_dist = np.abs((dates[prior_mask] - prior_target).days)
            prior_w = np.exp(-prior_dist / 10.0)
            prior_val = float(np.average(values[prior_mask], weights=prior_w))
            if prior_val > 50 and values[i] > 50:
                ratio = values[i] / prior_val
                ratios.append(ratio)
                proximity = np.exp(-offset_days / 60.0)
                ratio_weights.append(proximity)

    trend_factor = 1.0
    if len(ratios) >= 3:
        ratios_arr = np.array(ratios)
        weights_arr = np.array(ratio_weights)
        trend_factor = float(np.average(ratios_arr, weights=weights_arr))
        if seasonal_analog < 1500:
            trend_factor = float(np.clip(trend_factor, 0.82, 1.18))
        elif seasonal_analog < 5000:
            trend_factor = float(np.clip(trend_factor, 0.72, 1.30))
        else:
            trend_factor = float(np.clip(trend_factor, 0.65, 1.40))
    elif len(ratios) >= 2:
        trend_factor = float(np.clip(np.mean(ratios), 0.85, 1.15))

    seasonal_with_trend = seasonal_analog * trend_factor

    # --- Recent level: weighted average of last few observations ---
    if n >= 6:
        recent = float(np.average(values[-4:], weights=[0.15, 0.25, 0.30, 0.30]))
    elif n >= 2:
        recent = float(np.mean(values[-n:]))
    else:
        recent = float(values[0])

    # --- Gap-based blending ---
    if gap_weeks <= 1.5:
        # Very short gap: mostly recent
        prediction = 0.75 * recent + 0.25 * seasonal_with_trend
    elif gap_weeks <= 4.0:
        # Short gap: increasing seasonal weight
        w_s = 0.45 + 0.08 * (gap_weeks - 1.5)
        w_s = min(w_s, 0.70)
        prediction = w_s * seasonal_with_trend + (1.0 - w_s) * recent
    elif gap_weeks <= 10.0:
        # Moderate gap: mostly seasonal
        w_s = 0.75 + 0.025 * (gap_weeks - 4.0)
        w_s = min(w_s, 0.92)
        prediction = w_s * seasonal_with_trend + (1.0 - w_s) * recent
    else:
        # Large gap: purely seasonal with trend
        prediction = seasonal_with_trend

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
