"""Improved flu admissions forecasting with robust off-season handling and conservative ratio estimation.

Key improvements over parent:
1. Off-season detection with historical ceiling: prevents over-prediction during
   low-activity periods by capping seasonal predictions at a data-driven bound
2. Conservative off-season ratio damping: pulls ratio toward 1.0 when target is
   outside flu season, since off-season levels are stable year-over-year
3. Wider Gaussian-weighted seasonal window (±4 weeks, sigma=18) for smoother
   seasonal base estimates
4. Filtered week-level ratio: excludes very low values (<50) that introduce
   noise in the ratio estimation during off-season transitions
5. Slightly heavier weight on most recent year's seasonal reference (0.55 vs 0.50)
"""

import csv
import json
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

    def find_closest(target_date, max_gap=14):
        diffs = np.array([(d - target_date).days for d in dates])
        abs_diffs = np.abs(diffs)
        idx = int(np.argmin(abs_diffs))
        if abs_diffs[idx] <= max_gap:
            return idx
        return None

    # --- Season detection ---
    if n >= 8:
        baseline = float(np.percentile(vals, 10))
    else:
        baseline = float(np.min(vals))
    threshold = max(100.0, baseline * 1.5, baseline + 50)

    above = vals > threshold
    raw_seasons = []
    in_season = False
    start = 0
    for i in range(n):
        if above[i] and not in_season:
            in_season = True
            start = i
        elif not above[i] and in_season:
            in_season = False
            if i - start >= 4:
                raw_seasons.append([start, i - 1])
    if in_season and n - start >= 4:
        raw_seasons.append([start, n - 1])

    # Merge blocks separated by small gaps (<= 21 days)
    seasons = []
    for s, e in raw_seasons:
        if seasons and (dates[s] - dates[seasons[-1][1]]).days <= 21:
            seasons[-1][1] = e
        else:
            seasons.append([s, e])

    # --- Determine if target is in or near a season ---
    target_in_season = False
    for si, (s, e) in enumerate(seasons):
        s_start = dates[s]
        s_end = dates[e]
        if (
            s_start - timedelta(days=21)
            <= target_end_date
            <= s_end + timedelta(days=21)
        ):
            target_in_season = True
            break

    # --- Ratio estimation ---
    # Season-level ratio
    season_ratio = 1.0
    if len(seasons) >= 2:
        s1 = seasons[-1]
        s2 = seasons[-2]
        level1 = float(np.median(vals[s1[0] : s1[1] + 1]))
        level2 = float(np.median(vals[s2[0] : s2[1] + 1]))
        if level2 > 50:
            season_ratio = float(np.clip(level1 / level2, 0.4, 2.5))

    # Week-level ratio (last 6 weeks vs year-ago, filtered)
    week_ratios = []
    for i in range(min(6, n)):
        rd = dates[-(i + 1)]
        rv = vals[-(i + 1)]
        if rv < 50:
            continue
        rd_ly = rd - timedelta(days=364)
        idx_c = find_closest(rd_ly, max_gap=10)
        if idx_c is not None and vals[idx_c] > 50:
            week_ratios.append(float(rv) / float(vals[idx_c]))

    week_ratio = 1.0
    if len(week_ratios) >= 2:
        week_ratio = float(np.clip(np.median(week_ratios), 0.4, 2.5))

    # Combine ratios with context-aware weights
    if target_in_season:
        if len(seasons) >= 2:
            ratio = 0.5 * season_ratio + 0.5 * week_ratio
        else:
            ratio = week_ratio
    else:
        # Off-season: damp toward 1.0 (off-season levels are stable)
        ratio = 0.5 + 0.5 * week_ratio
        if len(seasons) >= 2:
            ratio = 0.4 * season_ratio + 0.6 * ratio

    ratio = float(np.clip(ratio, 0.3, 3.0))

    # --- Seasonal references with wider Gaussian window ---
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)

        offsets = [-28, -21, -14, -7, 0, 7, 14, 21, 28]
        window_vals = []
        window_weights = []
        for off in offsets:
            t = target_k + timedelta(days=off)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                window_vals.append(float(vals[idx]))
                window_weights.append(np.exp(-((off / 18.0) ** 2)))
        if window_vals:
            w = np.array(window_weights)
            w = w / w.sum()
            seasonal_refs.append((k, float(np.dot(w, window_vals))))

    # Build seasonal prediction
    if not seasonal_refs:
        seasonal_pred = max(0.0, float(np.median(vals[-min(8, n) :])))
    else:
        ref_values = np.array([v for _, v in seasonal_refs])

        # Robust outlier capping
        if len(ref_values) >= 2:
            med = float(np.median(ref_values))
            mad = float(np.median(np.abs(ref_values - med)))
            if mad > 10:
                capped = []
                for k, v in seasonal_refs:
                    if abs(v - med) > 3.0 * mad:
                        capped.append((k, med + np.sign(v - med) * 2.0 * mad))
                    else:
                        capped.append((k, v))
                seasonal_refs = capped

        if len(seasonal_refs) == 1:
            seasonal_base = seasonal_refs[0][1]
        elif len(seasonal_refs) == 2:
            seasonal_base = 0.65 * seasonal_refs[0][1] + 0.35 * seasonal_refs[1][1]
        else:
            seasonal_base = (
                0.55 * seasonal_refs[0][1]
                + 0.30 * seasonal_refs[1][1]
                + 0.15 * seasonal_refs[2][1]
            )

        seasonal_pred = seasonal_base * ratio

    # --- Off-season ceiling ---
    if not target_in_season:
        off_vals = [vals[i] for i in range(n) if dates[i].month in (6, 7, 8, 9)]
        if off_vals:
            off_ceiling = float(np.percentile(off_vals, 90)) * 2.0
            seasonal_pred = min(seasonal_pred, off_ceiling)

    # --- Recent estimate ---
    n_recent = min(4, n)
    recent_vals = vals[-n_recent:]
    recent_dates = dates[-n_recent:]

    ew_w = np.array([0.72**i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_ew = float(np.dot(ew_w, recent_vals))

    if n_recent >= 3:
        x = np.array([(d - last_date).days for d in recent_dates], dtype=float)
        if np.ptp(x) > 0:
            coeffs = np.polyfit(x, recent_vals.astype(float), 1)
            recent_trend = max(0.0, float(np.polyval(coeffs, gap_days)))
        else:
            recent_trend = float(recent_vals[-1])
    else:
        recent_trend = float(recent_vals[-1])

    if gap_days <= 14:
        recent_val = 0.5 * recent_trend + 0.5 * recent_ew
    elif gap_days <= 28:
        recent_val = 0.3 * recent_trend + 0.7 * recent_ew
    else:
        recent_val = recent_ew

    # --- Final blend with smoothstep transition ---
    if gap_days <= 7:
        pred = recent_val
    elif gap_days <= 35:
        t = float(np.clip((gap_days - 7) / 28.0, 0.0, 1.0))
        w_recent = 1.0 - t * t * (3.0 - 2.0 * t)
        pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred
    else:
        pred = seasonal_pred

    # Safety: ensure finite nonnegative
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, float(np.median(vals)))

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": float(pred)}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
