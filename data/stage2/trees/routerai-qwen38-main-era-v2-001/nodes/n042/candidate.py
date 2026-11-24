"""Improved seasonal analog forecasting with phase-aware year-to-year ratio.

Key improvements over parent:
1. Phase-aware ratio: computes the year-to-year intensity adjustment from
   observations in the same seasonal phase as the target date, rather than
   from the most recent observations which may be in a different seasonal phase.
2. Robust ratio estimation with individual ratio clipping and adaptive damping.
3. Adaptive blend weights that increase confidence in the 52-week analog when
   the phase-aware ratio is well-estimated.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def find_analog(dates, values, target_date, weeks_back, window_days=7):
    """Find the analog value at `weeks_back` weeks before target_date.

    Uses exponential distance weighting within the window.
    Returns None if no data is available in the window.
    """
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    analog_ts = analog_date.to_numpy()
    window = np.timedelta64(window_days, "D")

    mask = (dates >= analog_ts - window) & (dates <= analog_ts + window)

    if not mask.any():
        return None

    dist = np.abs((dates[mask] - analog_ts).astype("timedelta64[D]").astype(float))

    if len(dist) == 1:
        return float(values[mask][0])

    half_life = 3.5
    weights = np.power(0.5, dist / half_life)
    total_w = weights.sum()

    if total_w == 0:
        return float(values[mask][0])

    return float(np.dot(values[mask], weights) / total_w)


def compute_phase_ratio(dates, values, target_date, phase_window_days=28):
    """Compute year-to-year ratio from observations in the same seasonal phase as target.

    Looks at observations near (target_date - 52 weeks) and for each, computes
    the ratio to its own 52-week prior. This gives a seasonally-relevant ratio
    that is directly applicable to the target date's seasonal position.
    """
    target_prior = target_date - pd.Timedelta(weeks=52)
    target_prior_ts = target_prior.to_numpy()
    window = np.timedelta64(phase_window_days, "D")

    mask = (dates >= target_prior_ts - window) & (dates <= target_prior_ts + window)

    if not mask.any():
        return None

    ratios = []
    indices = np.where(mask)[0]
    for i in indices:
        d = pd.Timestamp(dates[i])
        prior_date = d - pd.Timedelta(weeks=52)
        prior_val = find_analog(dates, values, prior_date, 0, window_days=7)
        if prior_val is not None and prior_val > 50:
            ratio = values[i] / prior_val
            # Clip individual ratios to avoid outliers dominating
            ratio = float(np.clip(ratio, 0.3, 3.0))
            dist = abs(
                (dates[i] - target_prior_ts).astype("timedelta64[D]").astype(float)
            )
            weight = np.power(0.5, dist / (phase_window_days / 2.0))
            ratios.append((ratio, weight))

    if not ratios:
        return None

    total_w = sum(w for _, w in ratios)
    if total_w == 0:
        return None

    avg_ratio = sum(r * w for r, w in ratios) / total_w
    return float(np.clip(avg_ratio, 0.3, 3.0))


def compute_recent_ratio(dates, values, n_recent=8):
    """Compute a recent year-to-year ratio (fallback when phase-aware is unavailable)."""
    ratios = []
    for i in range(len(values) - 1, max(len(values) - 1 - n_recent, -1), -1):
        d = pd.Timestamp(dates[i])
        prior_date = d - pd.Timedelta(weeks=52)
        prior_val = find_analog(dates, values, prior_date, 0, window_days=7)
        if prior_val is not None and prior_val > 50:
            ratio = values[i] / prior_val
            ratio = float(np.clip(ratio, 0.3, 3.0))
            ratios.append((ratio, i))

    if not ratios:
        return 1.0

    max_idx = len(values) - 1
    weights = [np.power(0.7, max_idx - idx) for _, idx in ratios]
    total_w = sum(weights)
    avg_ratio = sum(r * w for (r, _), w in zip(ratios, weights)) / total_w

    # Damp toward 1.0 to avoid extreme adjustments
    damping = 0.7
    effective_ratio = 1.0 + (avg_ratio - 1.0) * damping

    return float(np.clip(effective_ratio, 0.5, 2.0))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = history["date"].to_numpy()
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = pd.Timestamp(dates[-1])
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    # Compute seasonal analogs
    analog_52 = find_analog(dates, values, target_end_date, 52, window_days=7)
    analog_104 = find_analog(dates, values, target_end_date, 104, window_days=7)
    analog_156 = find_analog(dates, values, target_end_date, 156, window_days=7)

    # Compute phase-aware ratio (preferred)
    phase_ratio = compute_phase_ratio(
        dates, values, target_end_date, phase_window_days=28
    )

    # Compute recent ratio (fallback)
    recent_ratio = compute_recent_ratio(dates, values, n_recent=8)

    # Choose ratio: prefer phase-aware with slightly less damping (more trust)
    if phase_ratio is not None:
        ratio = 1.0 + (phase_ratio - 1.0) * 0.8
        ratio = float(np.clip(ratio, 0.4, 2.5))
        ratio_confidence = 1.0
    else:
        ratio = recent_ratio
        ratio_confidence = 0.6

    # Build prediction based on gap size
    if gap_weeks <= 2.0:
        # Short gap: blend exponential smoothing level with adjusted seasonal analog
        alpha = 0.4
        level = values[-1]
        for i in range(n - 2, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level

        if analog_52 is not None:
            adjusted_analog = analog_52 * ratio
            # Higher weight on analog when ratio confidence is high
            w_analog = 0.4 + 0.2 * ratio_confidence
            prediction = (1 - w_analog) * level + w_analog * adjusted_analog
        else:
            prediction = level
    else:
        # Large gap: weighted blend of seasonal analogs
        candidates = []
        weights = []

        if analog_52 is not None:
            adjusted_52 = analog_52 * ratio
            candidates.append(adjusted_52)
            # Increase weight on 52-week analog when ratio confidence is high
            w52 = 0.55 + 0.15 * ratio_confidence
            weights.append(w52)

        if analog_104 is not None:
            candidates.append(analog_104)
            weights.append(0.25)

        if analog_156 is not None:
            candidates.append(analog_156)
            weights.append(0.10)

        if candidates:
            total_w = sum(weights)
            prediction = sum(v * w for v, w in zip(candidates, weights)) / total_w
        else:
            prediction = float(values[-1])

    if not np.isfinite(prediction):
        prediction = float(values[-1])

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
