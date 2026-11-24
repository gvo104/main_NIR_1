

```python
"""Improved seasonal forecasting with seasonally-aware trend estimation.

Key improvements over parent:
1. Seasonal similarity weighting in trend estimation: YoY pairs are weighted by
   their proximity to the target's position in the annual cycle, reducing the
   influence of trends estimated from different seasonal phases (e.g., using
   April decline trends to adjust an October ramp-up forecast).
2. Stronger trend damping (factor 0.3) and tighter clipping [0.80, 1.30]
   to limit the risk of trend over-correction on noisy estimates.
3. For small gaps (<=14 days), blend recent level with seasonal anchor
   (60/40 favoring seasonal) rather than using recent level alone.
4. Suppress trend when seasonal anchor is very low (< 500) to avoid
   amplifying noise in off-season predictions.
"""

import csv
import json
import math
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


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

    # --- Seasonal anchor with exponential kernel ---
    def get_seasonal_anchor(offset_days, scale=10.0, cutoff=21):
        anchor_date = target_end_date - timedelta(days=offset_days)
        abs_diffs = np.array([abs((d - anchor_date).days) for d in dates])
        w = np.exp(-abs_diffs / scale)
        w[abs_diffs > cutoff] = 0.0
        if w.sum() > 0:
            return float(np.sum(w * vals) / np.sum(w)), float(abs_diffs.min())
        return None, float(abs_diffs.min())

    seasonal_1y, s1_gap = get_seasonal_anchor(364)
    seasonal_2y, s2_gap = get_seasonal_anchor(728)

    # --- Trend estimation with seasonal similarity weighting ---
    target_doy = target_end_date.timetuple().tm_yday
    log_ratios = []
    pair_weights = []
    last_date_ord = last_date.toordinal()

    for i in range(n):
        d = dates[i]
        d_ly = d - timedelta(days=364)
        dd = np.array([abs((x - d_ly).days) for x in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= 7 and vals[ci] > 50:
            r = vals[i] / vals[ci]
            if 0.2 < r < 6.0:
                # Level weight: higher year-ago level = more reliable ratio
                level_w = vals[ci] / (vals[ci] + 600.0)
                # Recency weight: exponential decay, half-life ~13 weeks
                recency_days = last_date_ord - dates[i].toordinal()
                recency_w = math.exp(-recency_days / 91.0)
                # Seasonal similarity: how close is this pair's date to target in annual cycle
                pair_doy = d.timetuple().tm_yday
                diff = abs(target_doy - pair_doy)
                seasonal_dist = min(diff, 365 - diff)
                seasonal_w = max(math.exp(-seasonal_dist / 40.0), 0.02)

                log_ratios.append(math.log(r))
                pair_weights.append(level_w * recency_w * seasonal_w)

    # Compute damped trend ratio
    if len(log_ratios) >= 3:
        lw = np.array(log_ratios)
        pw = np.array(pair_weights)
        # Trimmed weighted mean: discard extreme log ratios
        n_keep = max(2, int(0.85 * len(lw)))
        abs_lr = np.abs(lw)
        order = np.argsort(abs_lr)
        keep_idx = order[:n_keep]
        lw_t = lw[keep_idx]
        pw_t = pw[keep_idx]
        raw_trend = math.exp(float(np.sum(lw_t * pw_t) / np.sum(pw_t)))
        # Strong damping toward 1.0
        trend_ratio = 1.0 + 0.3 * (raw_trend - 1.0)
        trend_ratio = float(np.clip(trend_ratio, 0.80, 1.30))
    elif len(log_ratios) == 2:
        raw_trend = math.exp(float(np.mean(log_ratios)))
        trend_ratio = 1.0 + 0.25 * (raw_trend - 1.0)
        trend_ratio = float(np.clip(trend_ratio, 0.80, 1.30))
    elif len(log_ratios) == 1:
        raw_trend = math.exp(log_ratios[0])
        trend_ratio = 1.0 + 0.2 * (raw_trend - 1.0)
        trend_ratio = float(np.clip(trend_ratio, 0.85, 1.25))
    else:
        trend_ratio = 1.0

    # Suppress trend for very low seasonal anchors (off-season noise)
    ref_anchor = seasonal_1y if seasonal_1y is not None else seasonal_2y
    if ref_anchor is not None and ref_anchor < 500:
        trend_ratio = 1.0

    # --- Prediction ---
    if gap_days <= 14:
        # Recent data is fresh; blend with seasonal anchor
        n_sm = min(4, n)
        recent = vals[-n_sm:]
        w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
        w = w / w.sum()
        recent_pred = float(np.sum(w * recent))

        if seasonal_1y is not None and s1_gap <= 21:
            seasonal_pred = seasonal_1y * trend_ratio
            pred = 0.4 * recent_pred + 0.6 * seasonal_pred
        elif seasonal_2y is not None and s2_gap <= 21:
            seasonal_pred = seasonal_2y * trend_ratio
            pred = 0.4 * recent_pred + 0.6 * seasonal_pred
        else:
            pred = recent_pred
    else:
        # Large gap: rely on seasonal anchors
        pred_1y = None
        pred_2y = None

        if seasonal_1y is not None and s1_gap <= 21:
            pred_1y = seasonal_1y * trend_ratio

        if seasonal_2y is not None and s2_gap <= 21:
            # More damped 2-year trend (partial mean reversion)
            trend_2y = 1.0 + 0.2 * (trend_ratio - 1.0)
            pred_2y = seasonal_2y * trend_2y

        if pred_1y is not None and pred_2y is not None:
            # Quality-based blending with slight preference for 1y
            q1 = math.exp(-s1_gap / 14.0) * 1.2
            q2 = math.exp(-s2_gap / 14.0)
            total_q = q1 + q2
            pred = (q1 / total_q) * pred_1y + (q2 / total_q) * pred_2y
        elif pred_1y is not None:
            pred = pred_1y
        elif pred_2y is not None:
            pred = pred_2y
        else:
            # No good seasonal anchor; fall back to recent level
            n_sm = min(4, n)
            recent = vals[-n_sm:]
            w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
            w = w / w.sum()
            pred = float(np.sum(w * recent))

    # Safety: ensure prediction is nonnegative and finite
    if not math.isfinite(pred) or pred < 0:
        pred = float(vals[-1]) if n > 0 else 0.0

    pred = max(0.0, pred)

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```