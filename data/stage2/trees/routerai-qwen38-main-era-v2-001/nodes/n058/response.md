

```python
"""Season-aware trend with current-season nowcasting for weekly flu admission forecasting.

Improvements over parent:
1. Season-aware trend: YoY ratios are weighted by day-of-year proximity to
   the target using a Gaussian kernel (sigma=40 days), so the trend reflects
   the same seasonal phase rather than an average across all seasons.
2. Current-season progress ratio: When observations exist in the same
   seasonal window as the target (within 56 days), a direct year-over-year
   comparison from those observations provides a highly relevant trend signal
   that is blended into the final forecast.
3. Adaptive signal blending with quality weights based on anchor proximity
   and signal relevance, giving the progress ratio a boost when available.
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
    target_doy = target_end_date.timetuple().tm_yday

    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    vals = np.array([float(r["admissions"]) for r in history])
    n = len(vals)

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days
    last_date_ord = last_date.toordinal()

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

    # --- Season-aware trend estimation ---
    # Weight each YoY pair by how close its day-of-year is to the target's
    log_ratios = []
    pair_weights = []

    for i in range(n):
        d = dates[i]
        d_ly = d - timedelta(days=364)
        dd = np.array([abs((x - d_ly).days) for x in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= 7 and vals[ci] > 30:
            r = vals[i] / vals[ci]
            if 0.1 < r < 10.0:
                # Seasonal proximity (Gaussian, sigma=40 days in doy space)
                doy_i = d.timetuple().tm_yday
                doy_diff = abs(doy_i - target_doy)
                doy_diff = min(doy_diff, 365 - doy_diff)
                season_w = math.exp(-(doy_diff ** 2) / (2 * 40.0 ** 2))

                # Level weight: higher year-ago level = more reliable ratio
                level_w = vals[ci] / (vals[ci] + 500.0)

                # Recency weight: half-life ~200 days
                recency_days = last_date_ord - d.toordinal()
                recency_w = math.exp(-recency_days / 200.0)

                log_ratios.append(math.log(r))
                pair_weights.append(season_w * level_w * recency_w)

    if len(log_ratios) >= 3:
        lw = np.array(log_ratios)
        pw = np.array(pair_weights)
        n_keep = max(2, int(0.80 * len(lw)))
        abs_lr = np.abs(lw)
        order = np.argsort(abs_lr)
        keep_idx = order[:n_keep]
        lw_t = lw[keep_idx]
        pw_t = pw[keep_idx]
        trend_ratio = math.exp(float(np.sum(lw_t * pw_t) / np.sum(pw_t)))
        clip_lo = 0.40 if len(log_ratios) >= 6 else 0.50
        clip_hi = 2.50 if len(log_ratios) >= 6 else 2.00
        trend_ratio = float(np.clip(trend_ratio, clip_lo, clip_hi))
    elif len(log_ratios) == 2:
        trend_ratio = float(np.clip(math.exp(float(np.mean(log_ratios))), 0.50, 2.00))
    elif len(log_ratios) == 1:
        trend_ratio = float(np.clip(math.exp(log_ratios[0]), 0.55, 1.80))
    else:
        trend_ratio = 1.0

    # --- Current-season progress ratio ---
    # Direct YoY comparison from observations in the same seasonal window
    progress_ratios = []
    progress_weights = []
    target_year = target_end_date.year

    for i in range(n):
        d = dates[i]
        if d.year != target_year:
            continue
        if d >= target_end_date:
            continue
        day_diff = (target_end_date - d).days
        if day_diff > 56:
            continue

        d_ly = d - timedelta(days=364)
        dd = np.array([abs((x - d_ly).days) for x in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= 7 and vals[ci] > 30:
            r = vals[i] / vals[ci]
            if 0.1 < r < 10.0:
                recency_w = math.exp(-day_diff / 21.0)
                level_w = vals[ci] / (vals[ci] + 500.0)
                progress_ratios.append(math.log(r))
                progress_weights.append(recency_w * level_w)

    progress_ratio = None
    if len(progress_ratios) >= 2:
        pr = np.array(progress_ratios)
        pw = np.array(progress_weights)
        n_keep = max(2, int(0.80 * len(pr)))
        abs_pr = np.abs(pr)
        order = np.argsort(abs_pr)
        keep_idx = order[:n_keep]
        pr_t = pr[keep_idx]
        pw_t = pw[keep_idx]
        progress_ratio = math.exp(float(np.sum(pr_t * pw_t) / np.sum(pw_t)))
        progress_ratio = float(np.clip(progress_ratio, 0.40, 2.50))
    elif len(progress_ratios) == 1:
        progress_ratio = float(np.clip(math.exp(progress_ratios[0]), 0.50, 2.00))

    # --- Final prediction ---
    if gap_days <= 14:
        # Very recent data, use directly with recency-weighted average
        n_sm = min(4, n)
        recent = vals[-n_sm:]
        w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
        w = w / w.sum()
        pred = float(np.sum(w * recent))
    else:
        candidates = []

        if seasonal_1y is not None and s1_gap <= 21:
            pred_1y = seasonal_1y * trend_ratio
            q1 = math.exp(-s1_gap / 12.0) * 1.3
            candidates.append((pred_1y, q1))

        if seasonal_2y is not None and s2_gap <= 21:
            pred_2y = seasonal_2y * (trend_ratio ** 0.8)
            q2 = math.exp(-s2_gap / 12.0)
            candidates.append((pred_2y, q2))

        # Progress-based prediction: most relevant when same-season data exists
        if progress_ratio is not None and seasonal_1y is not None and s1_gap <= 21:
            pred_prog = seasonal_1y * progress_ratio
            q3 = 1.5
            candidates.append((pred_prog, q3))

        if candidates:
            total_q = sum(q for _, q in candidates)
            pred = sum(p * (q / total_q) for p, q in candidates)
        else:
            # Fallback: recent level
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