"""Multi-season analog with adaptive blending and robust median-based trend adjustment.

Improvements over parent:
1. Blends 52-week and 104-week seasonal analogs weighted by confidence (obs count).
2. Wider analog window (±6 weeks) with flatter exponential decay (sigma=21d) for
   smoother, more robust seasonal estimates.
3. Uses median ratio for trend factor (robust to outliers) with wider clip [0.70, 1.30].
4. For moderate gaps (1.5-6 weeks), blends the recent exponential-smoothed level
   with the seasonal analog, weighting the analog more as the gap widens.
5. Fallback chain: 52w analog -> 104w analog -> median of recent 12 obs.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def compute_seasonal_analog(dates, values, target_date, window_days=42, sigma=21.0):
    """Compute a weighted seasonal analog for target_date. Returns (analog, confidence)."""
    mask = (dates >= target_date - pd.Timedelta(days=window_days)) & (
        dates <= target_date + pd.Timedelta(days=window_days)
    )
    count = int(mask.sum())
    if count < 2:
        return None, 0.0
    dist = np.abs((dates[mask] - target_date).days)
    weights = np.exp(-dist / sigma)
    analog = float(np.average(values[mask], weights=weights))
    confidence = min(count, 8) / 8.0
    return analog, confidence


def exp_smooth_recent(values, n, alpha=0.35, lookback=8):
    """Exponential smoothing on the most recent `lookback` observations."""
    level = values[-1]
    for i in range(n - 1, max(n - lookback, -1), -1):
        level = alpha * values[i] + (1 - alpha) * level
    return level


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

    if gap_weeks <= 1.5:
        # Very short gap: pure exponential smoothing on recent observations
        prediction = exp_smooth_recent(values, n, alpha=0.4, lookback=8)

    elif gap_weeks <= 6.0:
        # Moderate gap: blend recent level with seasonal analog
        recent_level = exp_smooth_recent(values, n, alpha=0.35, lookback=8)
        target_52w = target_end_date - pd.Timedelta(weeks=52)
        analog_52, conf_52 = compute_seasonal_analog(dates, values, target_52w)

        if analog_52 is not None:
            # Weight analog more as gap widens (1.5 -> 6 weeks maps to 0.5 -> 0.85)
            analog_weight = 0.5 + 0.07 * (gap_weeks - 1.5)
            analog_weight = min(analog_weight, 0.85)
            prediction = analog_52 * analog_weight + recent_level * (
                1.0 - analog_weight
            )
        else:
            prediction = recent_level

    else:
        # Large gap: multi-season analog with trend adjustment
        target_52w = target_end_date - pd.Timedelta(weeks=52)
        target_104w = target_end_date - pd.Timedelta(weeks=104)

        analog_52, conf_52 = compute_seasonal_analog(dates, values, target_52w)
        analog_104, conf_104 = compute_seasonal_analog(dates, values, target_104w)

        # Blend available analogs by confidence
        if analog_52 is not None and analog_104 is not None:
            total_conf = conf_52 + conf_104
            if total_conf > 0:
                seasonal_base = (
                    analog_52 * conf_52 + analog_104 * conf_104
                ) / total_conf
            else:
                seasonal_base = analog_52
        elif analog_52 is not None:
            seasonal_base = analog_52
        elif analog_104 is not None:
            seasonal_base = analog_104
        else:
            # Fallback: median of recent 12 observations
            seasonal_base = float(np.median(values[-min(12, n) :]))

        # Trend adjustment: median YoY ratio from the most recent 10 observations
        ratios = []
        for i in range(max(0, n - 10), n):
            obs_date = dates[i]
            prior_target = obs_date - pd.Timedelta(weeks=52)
            prior_mask = (dates >= prior_target - pd.Timedelta(days=10)) & (
                dates <= prior_target + pd.Timedelta(days=10)
            )
            if prior_mask.sum() >= 1:
                prior_val = float(np.median(values[prior_mask]))
                if prior_val > 100 and values[i] > 100:
                    ratios.append(values[i] / prior_val)

        if len(ratios) >= 3:
            trend_factor = float(np.median(ratios))
            trend_factor = float(np.clip(trend_factor, 0.70, 1.30))
            prediction = seasonal_base * trend_factor
        elif len(ratios) >= 1:
            trend_factor = float(np.clip(np.mean(ratios), 0.80, 1.20))
            prediction = seasonal_base * trend_factor
        else:
            prediction = seasonal_base

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
