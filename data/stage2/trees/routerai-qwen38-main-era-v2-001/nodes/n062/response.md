

```python
"""Improved flu forecasting with gap-aware trend signal prioritization.

Key improvement over parent: When the observation gap is large (data from a
different season), the direct multi-year seasonal anchor ratio is elevated to
the primary trend signal, while off-season YoY ratios are downweighted. This
reduces systematic bias from applying off-season growth rates to on-season
predictions.

Additional refinements:
- Wider seasonal anchor window (21 days, sigma=10) for more stable estimates
- Gap-aware adaptive shrinkage: more conservative when extrapolating across seasons
- Season-gated ratio computation (50 DOY window around target)
- Reduced multi-year anchor weights (0.35, 0.12) to trust recent year more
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


def compute_season_ratios(dates, vals, target_doy, season_window=50, match_window=14, min_denom=30):
    """YoY log-ratios restricted to the same seasonal phase as target."""
    n = len(vals)
    log_ratios = []
    ratio_weights = []

    for i in range(n):
        rd = dates[i]
        rd_ly = rd - timedelta(days=364)
        dd = np.array([abs((d - rd_ly).days) for d in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= match_window and vals[ci] > min_denom:
            rd_doy = rd.timetuple().tm_yday
            doy_diff = abs(rd_doy - target_doy)
            doy_diff = min(doy_diff, 365 - doy_diff)
            if doy_diff <= season_window:
                r = vals[i] / vals[ci]
                if r > 0:
                    season_w = math.exp(-(doy_diff ** 2) / (2 * 28.0 ** 2))
                    mag_w = min(vals[ci], 4000.0) / 4000.0
                    recency_w = math.exp(-(n - 1 - i) / 28.0)
                    total_w = season_w * mag_w * recency_w
                    if total_w > 0.004:
                        log_ratios.append(math.log(r))
                        ratio_weights.append(total_w)

    return log_ratios, ratio_weights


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

    # --- Seasonal anchors ---
    anchor_1y, gap_1y = get_seasonal_anchor(dates, vals, target_end_date, 1)
    anchor_2y, gap_2y = get_seasonal_anchor(dates, vals, target_end_date, 2)
    anchor_3y, gap_3y = get_seasonal_anchor(dates, vals, target_end_date, 3)

    # --- Trend estimation with gap-aware signal weighting ---
    log_ratios, ratio_weights = compute_season_ratios(dates, vals, target_doy)

    trend_signals = []
    signal_weights = []

    # Determine if we're in the same season as our recent data
    in_season = gap_days <= 56

    # Signal 1: Season-matched YoY ratios
    if len(log_ratios) >= 2:
        lw = np.array(log_ratios)
        rw = np.array(ratio_weights)
        sorted_idx = np.argsort(lw)
        sorted_w = rw[sorted_idx]
        cumulative_w = np.cumsum(sorted_w) / np.sum(sorted_w)
        median_idx = int(np.searchsorted(cumulative_w, 0.5))
        median_idx = min(median_idx, len(lw) - 1)
        trend_median = lw[sorted_idx[median_idx]]
        trend_mean = float(np.sum(lw * rw) / np.sum(rw))
        alpha = 0.6 if len(log_ratios) >= 5 else 0.4
        combined_log = alpha * trend_median + (1 - alpha) * trend_mean
        ratio_trend = math.exp(combined_log)
        conf = min(1.0, len(log_ratios) / 6.0)
        # When out of season, downweight ratio-based trend (off-season ratios
        # don't reliably represent on-season dynamics)
        ratio_w = 1.0 * conf if in_season else 0.4 * conf
        trend_signals.append(ratio_trend)
        signal_weights.append(ratio_w)

    # Signal 2: Direct 2-year anchor ratio (most relevant when out of season)
    if anchor_1y is not None and anchor_2y is not None and anchor_2y > 30:
        direct_2y = float(np.clip(anchor_1y / anchor_2y, 0.3, 3.0))
        if in_season:
            w_2y = 0.7 if gap_2y <= 7 else 0.4 if gap_2y <= 21 else 0.2
        else:
            # Out of season: this is the primary trend signal
            w_2y = 1.5 if gap_2y <= 7 else 0.8 if gap_2y <= 21 else 0.4
        trend_signals.append(direct_2y)
        signal_weights.append(w_2y)

    # Signal 3: 3-year anchor ratio (converted to 1-year equivalent)
    if anchor_1y is not None and anchor_3y is not None and anchor_3y > 30:
        direct_3y = float(np.clip(anchor_1y / anchor_3y, 0.2, 4.0)) ** 0.5
        if in_season:
            w_3y = 0.4 if gap_3y <= 7 else 0.2 if gap_3y <= 21 else 0.1
        else:
            w_3y = 0.7 if gap_3y <= 7 else 0.3 if gap_3y <= 21 else 0.1
        trend_signals.append(direct_3y)
        signal_weights.append(w_3y)

    # Combine trend signals
    if trend_signals:
        combined_trend = float(
            np.sum(np.array(trend_signals) * np.array(signal_weights))
            / np.sum(signal_weights)
        )
        total_w = sum(signal_weights)
    else:
        combined_trend = 1.0
        total_w = 0.0

    # Gap-aware adaptive shrinkage
    if gap_days > 100:
        base_shrink = 0.45
    elif gap_days > 50:
        base_shrink = 0.38
    elif gap_days > 21:
        base_shrink = 0.33
    else:
        base_shrink = 0.30

    if total_w >= 2.5:
        shrink = base_shrink * 0.75
    elif total_w >= 1.5:
        shrink = base_shrink * 0.9
    elif total_w >= 0.5:
        shrink = base_shrink
    else:
        shrink = min(0.70, base_shrink * 1.4)

    trend_ratio = 1.0 + shrink * (combined_trend - 1.0)
    trend_ratio = float(np.clip(trend_ratio, 0.5, 2.0))

    # --- Multi-year seasonal base ---
    seasonal_components = []
    seasonal_comp_weights = []
    if anchor_1y is not None:
        seasonal_components.append(anchor_1y)
        seasonal_comp_weights.append(1.0)
    if anchor_2y is not None:
        seasonal_components.append(anchor_2y)
        seasonal_comp_weights.append(0.35)
    if anchor_3y is not None:
        seasonal_components.append(anchor_3y)
        seasonal_comp_weights.append(0.12)

    if seasonal_components:
        multi_year_seasonal = float(
            np.sum(np.array(seasonal_components) * np.array(seasonal_comp_weights))
            / np.sum(seasonal_comp_weights)
        )
    else:
        multi_year_seasonal = None

    # --- Recent level ---
    n_sm = min(4, n)
    recent = vals[-n_sm:]
    if n_sm >= 2:
        w_recent = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
        w_recent = w_recent / w_recent.sum()
        recent_level = float(np.sum(w_recent * recent))
    else:
        recent_level = float(recent[0])

    # --- Seasonal prediction ---
    if anchor_1y is not None and gap_1y <= 21:
        seasonal_pred = anchor_1y * trend_ratio
    elif multi_year_seasonal is not None:
        seasonal_pred = multi_year_seasonal * (1.0 + 0.5 * (trend_ratio - 1.0))
    else:
        seasonal_pred = recent_level

    # --- Blending ---
    if gap_days <= 7:
        blend_w = 0.70
    elif gap_days <= 14:
        blend_w = 0.45
    elif gap_days <= 28:
        blend_w = 0.20
    elif gap_days <= 56:
        blend_w = 0.05
    else:
        blend_w = 0.0

    pred = blend_w * recent_level + (1.0 - blend_w) * seasonal_pred
    pred = max(0.0, pred)

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```