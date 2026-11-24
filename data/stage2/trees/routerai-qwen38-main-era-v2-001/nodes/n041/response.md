

```python
"""Conservative seasonal analog with robust year-over-year intensity adjustment.

Improvements over parent:
1. Wider analog window (±14 days) with multi-level fallback (±21, ±28) for
   more robust analog matching and fewer None returns.
2. Much more conservative ratio damping (0.2-0.4 vs 0.7) with tight clipping
   [0.75, 1.35] to avoid over-correction when ratios are computed from a
   different seasonal phase than the target.
3. Robust ratio estimation using weighted median with outlier rejection and
   variance-adaptive damping.
4. Smooth gap-based blending instead of hard thresholds, reducing prediction
   discontinuities at gap boundaries.
5. Multi-analog ensemble with availability-aware weights and a sanity clamp
   to prevent extreme predictions.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def find_analog(dates, values, target_date, weeks_back):
    """Find the analog value at `weeks_back` weeks before target_date.

    Uses exponential distance weighting with multi-level window fallback.
    """
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    analog_ts = analog_date.to_numpy()

    for window_days in [14, 21, 28]:
        w = np.timedelta64(window_days, "D")
        mask = (dates >= analog_ts - w) & (dates <= analog_ts + w)
        if not mask.any():
            continue
        dist = np.abs((dates[mask] - analog_ts).astype("timedelta64[D]").astype(float))
        if len(dist) == 1:
            return float(values[mask][0])
        half_life = 5.0
        weights = np.power(0.5, dist / half_life)
        total_w = weights.sum()
        if total_w == 0:
            return float(values[mask][0])
        return float(np.dot(values[mask], weights) / total_w)

    # Nearest-neighbor fallback
    if len(dates) == 0:
        return None
    dists = np.abs((dates - analog_ts).astype("timedelta64[D]").astype(float))
    idx = np.argmin(dists)
    if dists[idx] > 42:
        return None
    return float(values[idx])


def compute_ratio(dates, values):
    """Compute a conservative year-over-year intensity ratio.

    Uses weighted median for robustness, with adaptive damping based on
    sample size and variance. Returns 1.0 (no adjustment) when uncertain.
    """
    n = len(values)
    ratios = []
    for i in range(n - 1, max(n - 1 - 15, -1), -1):
        d = pd.Timestamp(dates[i])
        prior_date = d - pd.Timedelta(weeks=52)
        prior_val = find_analog(dates, values, prior_date, 0)
        if prior_val is not None and prior_val > 80 and values[i] > 80:
            r = values[i] / prior_val
            if 0.3 < r < 3.0:  # Reject extreme outliers
                ratios.append((r, i))

    if len(ratios) < 3:
        return 1.0

    max_idx = n - 1
    r_vals = np.array([r for r, _ in ratios])
    weights = np.array([np.power(0.8, max_idx - idx) for _, idx in ratios])

    # Weighted median (robust to outliers)
    sorted_idx = np.argsort(r_vals)
    sorted_r = r_vals[sorted_idx]
    sorted_w = weights[sorted_idx]
    cum_w = np.cumsum(sorted_w)
    median_pos = np.searchsorted(cum_w, cum_w[-1] / 2.0)
    weighted_median = float(sorted_r[min(median_pos, len(sorted_r) - 1)])

    # Compute weighted std for confidence
    weighted_mean = float(np.dot(r_vals, weights) / weights.sum())
    weighted_var = float(np.sum(weights * (r_vals - weighted_mean) ** 2) / weights.sum())
    weighted_std = np.sqrt(weighted_var)

    # Adaptive damping: more conservative with less data or higher variance
    if weighted_std > 0.4:
        damping = 0.15
    elif weighted_std > 0.25:
        damping = 0.25
    elif len(ratios) >= 10:
        damping = 0.35
    elif len(ratios) >= 6:
        damping = 0.30
    else:
        damping = 0.20

    effective = 1.0 + (weighted_median - 1.0) * damping
    return float(np.clip(effective, 0.75, 1.35))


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
    analog_52 = find_analog(dates, values, target_end_date, 52)
    analog_104 = find_analog(dates, values, target_end_date, 104)
    analog_156 = find_analog(dates, values, target_end_date, 156)

    # Compute conservative ratio
    ratio = compute_ratio(dates, values)

    # Recent level via exponential smoothing
    alpha = 0.3
    level = values[-1]
    for i in range(n - 1, max(n - 12, -1), -1):
        level = alpha * values[i] + (1 - alpha) * level

    # Build prediction with smooth gap-based blending
    if analog_52 is not None:
        adjusted_52 = analog_52 * ratio
    else:
        adjusted_52 = None

    if gap_weeks <= 1.0:
        if adjusted_52 is not None:
            prediction = 0.35 * level + 0.65 * adjusted_52
        else:
            prediction = level
    elif gap_weeks <= 6.0:
        if adjusted_52 is not None:
            # Smoothly shift weight from level to analog
            w_analog = 0.55 + 0.04 * gap_weeks  # ranges ~0.59 to ~0.79
            w_analog = min(w_analog, 0.80)
            prediction = (1.0 - w_analog) * level + w_analog * adjusted_52
        else:
            prediction = level
    else:
        # Large gap: primarily seasonal analogs
        candidates = []
        if adjusted_52 is not None:
            candidates.append((adjusted_52, 0.72))
        if analog_104 is not None:
            candidates.append((analog_104, 0.18))
        if analog_156 is not None:
            candidates.append((analog_156, 0.10))

        if candidates:
            total_w = sum(w for _, w in candidates)
            prediction = sum(v * w for v, w in candidates) / total_w
        else:
            prediction = level

    # Sanity clamp: prevent predictions far outside recent observed range
    recent_window = values[-min(26, n):]
    max_recent = float(np.max(recent_window))
    if prediction > max_recent * 2.5:
        prediction = max_recent * 2.5
    if prediction < 0:
        prediction = 0.0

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
```