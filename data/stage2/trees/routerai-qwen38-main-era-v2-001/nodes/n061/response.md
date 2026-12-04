

```python
"""Improved influenza forecasting with trajectory-aware ensemble and phase-matched trend.

Improvements over parent:
1. Trajectory projection: damped week-over-week growth/decay projected forward to
   target date, with noise guards (CV check, minimum level) to prevent unreliable
   projections from noisy or near-zero data
2. Tighter season-phase kernel (sigma=30 vs 45) for trend estimation, emphasizing
   ratios from similar seasonal positions to the target
3. Wider seasonal anchor window (21d, sigma=10 vs 14d, sigma=8) for robustness
   to data gaps
4. Smooth gap-dependent blending between short-term trajectory and seasonal signal,
   with additional dampening when recent level is very low
5. Conservative trajectory damping (0.5) and clipping to prevent extreme projections
"""

import csv
import json
import math
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def get_seasonal_anchor(dates, vals, target, years_ago, window=21, sigma=10.0):
    """Proximity-weighted seasonal value for a given year offset."""
    target_date = target - timedelta(days=364 * years_ago)
    abs_diffs = np.array([abs((d - target_date).days) for d in dates])
    w = np.exp(-abs_diffs / sigma)
    w[abs_diffs > window] = 0.0
    if w.sum() > 0:
        val = float(np.sum(w * vals) / np.sum(w))
        gap = float(abs_diffs.min())
        return val, gap
    return None, 999


def compute_trend(dates, vals, target_doy, match_window=14, min_denom=15):
    """Trend from YoY ratios with season-phase awareness."""
    n = len(vals)
    log_ratios = []
    ratio_weights = []

    for i in range(n):
        rd = dates[i]
        rd_ly = rd - timedelta(days=364)
        dd = np.array([abs((d - rd_ly).days) for d in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= match_window and vals[ci] > min_denom:
            r = vals[i] / vals[ci]
            if r > 0.05:
                rd_doy = rd.timetuple().tm_yday
                doy_diff = abs(rd_doy - target_doy)
                doy_diff = min(doy_diff, 365 - doy_diff)
                season_w = math.exp(-(doy_diff ** 2) / (2 * 30.0 ** 2))
                mag_w = min(vals[ci], 2000.0) / 2000.0
                recency_w = math.exp(-(n - 1 - i) / 28.0)
                total_w = season_w * mag_w * recency_w
                if total_w > 0.005:
                    log_ratios.append(math.log(r))
                    ratio_weights.append(total_w)

    if len(log_ratios) == 0:
        return 1.0
    if len(log_ratios) == 1:
        return math.exp(log_ratios[0])

    lw = np.array(log_ratios)
    rw = np.array(ratio_weights)

    trend_mean = float(np.sum(lw * rw) / np.sum(rw))

    sorted_idx = np.argsort(lw)
    sorted_w = rw[sorted_idx]
    cumulative_w = np.cumsum(sorted_w) / np.sum(sorted_w)
    median_idx = int(np.searchsorted(cumulative_w, 0.5))
    median_idx = min(median_idx, len(lw) - 1)
    trend_median = lw[sorted_idx[median_idx]]

    alpha = 0.55 if len(log_ratios) >= 5 else 0.45
    combined_log = alpha * trend_median + (1 - alpha) * trend_mean
    return math.exp(combined_log)


def compute_trajectory(dates, vals, target, max_weeks=6):
    """Damped trajectory projection with noise guards."""
    n = len(vals)
    if n < 4:
        return None

    k = min(max_weeks, n)
    recent_vals = vals[-k:]
    recent_dates = dates[-k:]

    mean_recent = float(np.mean(recent_vals))
    if mean_recent < 100:
        return None

    cv = float(np.std(recent_vals)) / mean_recent
    if cv > 0.45:
        return None

    ratios = []
    for i in range(1, k):
        if recent_vals[i - 1] > 10:
            ratios.append(recent_vals[i] / recent_vals[i - 1])

    if len(ratios) < 2:
        return None

    w = np.linspace(0.3, 1.0, len(ratios))
    w = w / w.sum()
    avg_ratio = float(np.sum(w * np.array(ratios)))

    damp = 0.5
    avg_ratio = 1.0 + damp * (avg_ratio - 1.0)
    avg_ratio = float(np.clip(avg_ratio, 0.5, 2.0))

    weeks_ahead = (target - recent_dates[-1]).days / 7.0
    if weeks_ahead <= 0:
        return None

    base = float(np.mean(recent_vals[-2:]))
    proj = base * (avg_ratio ** weeks_ahead)
    proj = float(np.clip(proj, 0, 50000))

    if base > 50:
        if proj > 3.0 * base:
            proj = 2.0 * base
        elif proj < 0.33 * base:
            proj = 0.5 * base

    return proj


def main():
    with open("input/history.csv", newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))

    with open("input/task.json", encoding="utf-8") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    vals = np.array([float(r["admissions"]) for r in history])
    n = len(vals)

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days
    target_doy = target_end_date.timetuple().tm_yday

    # Seasonal anchors
    seasonal_1y, gap_1y = get_seasonal_anchor(dates, vals, target_end_date, 1)
    seasonal_2y, gap_2y = get_seasonal_anchor(dates, vals, target_end_date, 2)

    # Trend estimation
    trend_ratio = compute_trend(dates, vals, target_doy)

    # Direct 2-year ratio as additional signal
    if seasonal_1y is not None and seasonal_2y is not None and seasonal_2y > 20:
        direct_2y = float(np.clip(seasonal_1y / seasonal_2y, 0.3, 3.0))
        trend_ratio = 0.65 * trend_ratio + 0.35 * direct_2y

    # Shrinkage toward 1.0
    lambda_shrink = 0.30
    trend_ratio = 1.0 + lambda_shrink * (trend_ratio - 1.0)
    trend_ratio = float(np.clip(trend_ratio, 0.5, 2.0))

    # Seasonal prediction
    if seasonal_1y is not None and gap_1y <= 14:
        seasonal_pred = seasonal_1y * trend_ratio
    elif seasonal_1y is not None:
        seasonal_pred = seasonal_1y * (1.0 + 0.5 * (trend_ratio - 1.0))
    elif seasonal_2y is not None:
        seasonal_pred = seasonal_2y * (1.0 + 0.3 * (trend_ratio - 1.0))
    else:
        seasonal_pred = float(vals[-1])

    # Trajectory projection
    traj_pred = compute_trajectory(dates, vals, target_end_date)

    # Recent level (fallback short-term signal)
    n_sm = min(4, n)
    recent = vals[-n_sm:]
    if n_sm >= 2:
        w_recent = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
        w_recent = w_recent / w_recent.sum()
        recent_level = float(np.sum(w_recent * recent))
    else:
        recent_level = float(recent[0])

    # Short-term signal: trajectory if reliable, else recent level
    if traj_pred is not None:
        short_term = traj_pred
    else:
        short_term = recent_level

    # Gap-dependent blending
    if gap_days <= 0:
        pred = short_term
    elif gap_days <= 7:
        w_short = 0.70
    elif gap_days <= 14:
        w_short = 0.50
    elif gap_days <= 28:
        w_short = 0.30
    elif gap_days <= 56:
        w_short = 0.10
    else:
        w_short = 0.0

    # Additional dampening when recent level is very low (seasonal transition)
    if recent_level < 500 and gap_days > 14:
        w_short = min(w_short, 0.15)

    pred = w_short * short_term + (1.0 - w_short) * seasonal_pred
    pred = max(0.0, pred)

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```