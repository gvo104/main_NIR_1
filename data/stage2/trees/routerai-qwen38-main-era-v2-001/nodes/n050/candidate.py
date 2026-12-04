"""Improved flu admissions forecasting with cross-correlation seasonal alignment
and multi-year ratio estimation.

Key improvements over parent:
1. Cross-correlation alignment: matches the current partial season to the
   previous full season via correlation + ratio consistency scoring, giving
   a precise phase offset and local scaling ratio
2. Multi-year ratio: weighted average of all consecutive season-pair ratios
   for more stable year-over-year scaling
3. Peak-ratio sanity blend: combines cross-correlation ratio with peak-level
   ratio to guard against alignment failures
4. Median-based seasonal ensemble: uses median of available seasonal
   candidates (aligned + Gaussian reference) for robustness
5. Adaptive gap blending with adjusted transition curve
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

    # --- Identify flu seasons ---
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

    # Merge blocks separated by small gaps (<= 14 days)
    seasons = []
    for s, e in raw_seasons:
        if seasons and (dates[s] - dates[seasons[-1][1]]).days <= 14:
            seasons[-1][1] = e
        else:
            seasons.append([s, e])

    # --- Multi-year ratio (weighted average of consecutive season pairs) ---
    ratios_multi = []
    for i in range(1, len(seasons)):
        s_cur = seasons[i]
        s_prev = seasons[i - 1]
        level_cur = float(np.median(vals[s_cur[0] : s_cur[1] + 1]))
        level_prev = float(np.median(vals[s_prev[0] : s_prev[1] + 1]))
        if level_prev > 50:
            r = level_cur / level_prev
            r = float(np.clip(r, 0.2, 4.0))
            ratios_multi.append(r)

    if ratios_multi:
        w = np.array(
            [0.7 ** (len(ratios_multi) - 1 - i) for i in range(len(ratios_multi))]
        )
        w /= w.sum()
        multi_ratio = float(np.average(ratios_multi, weights=w))
    else:
        multi_ratio = 1.0
    multi_ratio = float(np.clip(multi_ratio, 0.3, 3.0))

    # --- Peak-level ratio ---
    peak_ratio = 1.0
    if len(seasons) >= 2:
        s1 = seasons[-1]
        s2 = seasons[-2]
        peak1 = float(np.max(vals[s1[0] : s1[1] + 1]))
        peak2 = float(np.max(vals[s2[0] : s2[1] + 1]))
        if peak2 > 50:
            peak_ratio = float(np.clip(peak1 / peak2, 0.2, 4.0))

    # --- Cross-correlation seasonal alignment ---
    aligned_pred = None
    local_ratio = multi_ratio
    in_current_season = vals[-1] > threshold

    if in_current_season and len(seasons) >= 2:
        s_cur = seasons[-1]
        s_prev = seasons[-2]
        cur_vals = vals[s_cur[0] : s_cur[1] + 1].astype(float)
        prev_vals = vals[s_prev[0] : s_prev[1] + 1].astype(float)

        if len(cur_vals) >= 4:
            best_offset = 0
            best_score = -np.inf

            for offset in range(-5, 6):
                pairs = []
                for i in range(len(cur_vals)):
                    j = i + offset
                    if 0 <= j < len(prev_vals):
                        if cur_vals[i] > 30 and prev_vals[j] > 30:
                            pairs.append((cur_vals[i], prev_vals[j]))

                if len(pairs) >= 3:
                    cv = np.array([p[0] for p in pairs])
                    pv = np.array([p[1] for p in pairs])
                    if np.std(cv) > 20 and np.std(pv) > 20:
                        corr = np.corrcoef(cv, pv)[0, 1]
                        ratio_vals = cv / pv
                        mean_r = np.mean(ratio_vals)
                        if mean_r > 0.01:
                            cv_ratio = np.std(ratio_vals) / mean_r
                            ratio_consistency = 1.0 / (1.0 + cv_ratio)
                        else:
                            ratio_consistency = 0.5
                        score = corr * 0.65 + ratio_consistency * 0.35
                        if np.isfinite(score) and score > best_score:
                            best_score = score
                            best_offset = offset

            # Compute local ratio from aligned pairs
            aligned_pairs = []
            for i in range(len(cur_vals)):
                j = i + best_offset
                if 0 <= j < len(prev_vals):
                    if cur_vals[i] > 30 and prev_vals[j] > 30:
                        aligned_pairs.append((cur_vals[i], prev_vals[j]))

            if len(aligned_pairs) >= 2:
                ratio_vals = np.array([p[0] / p[1] for p in aligned_pairs])
                w = np.array(
                    [0.85 ** (len(ratio_vals) - 1 - i) for i in range(len(ratio_vals))]
                )
                w /= w.sum()
                local_ratio = float(np.average(ratio_vals, weights=w))
                local_ratio = float(np.clip(local_ratio, 0.2, 4.0))

                # Blend with peak ratio for robustness
                local_ratio = 0.7 * local_ratio + 0.3 * peak_ratio
                local_ratio = float(np.clip(local_ratio, 0.2, 4.0))

            # Find target position in previous season
            cur_start = dates[s_cur[0]]
            target_pos_weeks = (target_end_date - cur_start).days / 7.0
            prev_start = dates[s_prev[0]]
            target_prev_date = prev_start + timedelta(
                weeks=target_pos_weeks - best_offset
            )
            idx_tp = find_closest(target_prev_date, max_gap=14)

            if idx_tp is not None and s_prev[0] <= idx_tp <= s_prev[1]:
                aligned_pred = float(vals[idx_tp]) * local_ratio
            else:
                # Try nearby positions
                for try_off in range(-2, 3):
                    target_try = prev_start + timedelta(
                        weeks=target_pos_weeks - best_offset + try_off
                    )
                    idx_try = find_closest(target_try, max_gap=10)
                    if idx_try is not None and s_prev[0] <= idx_try <= s_prev[1]:
                        aligned_pred = float(vals[idx_try]) * local_ratio
                        break

    # --- Seasonal references (Gaussian-weighted, multi-year) ---
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        offsets = [-21, -14, -7, 0, 7, 14, 21]
        window_vals = []
        window_weights = []
        for off in offsets:
            t = target_k + timedelta(days=off)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                window_vals.append(float(vals[idx]))
                window_weights.append(np.exp(-((off / 14.0) ** 2)))
        if window_vals:
            w = np.array(window_weights)
            w = w / w.sum()
            seasonal_refs.append((k, float(np.dot(w, window_vals))))

    # Build seasonal prediction from Gaussian references
    seasonal_pred = None
    if seasonal_refs:
        if len(seasonal_refs) == 1:
            seasonal_base = seasonal_refs[0][1]
        elif len(seasonal_refs) == 2:
            seasonal_base = 0.6 * seasonal_refs[0][1] + 0.4 * seasonal_refs[1][1]
        else:
            seasonal_base = (
                0.5 * seasonal_refs[0][1]
                + 0.3 * seasonal_refs[1][1]
                + 0.2 * seasonal_refs[2][1]
            )

        # Use best available ratio
        if aligned_pred is not None:
            best_ratio = local_ratio
        else:
            best_ratio = multi_ratio
        seasonal_pred = seasonal_base * best_ratio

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

    # --- Final blend ---
    seasonal_candidates = []
    if aligned_pred is not None and aligned_pred > 0:
        seasonal_candidates.append(aligned_pred)
    if seasonal_pred is not None and seasonal_pred > 0:
        seasonal_candidates.append(seasonal_pred)

    if gap_days <= 7:
        # Primarily recent, small seasonal blend
        if seasonal_candidates:
            seasonal_blend = float(np.median(seasonal_candidates))
            pred = 0.75 * recent_val + 0.25 * seasonal_blend
        else:
            pred = recent_val
    elif gap_days <= 35:
        t = np.clip((gap_days - 7) / 28.0, 0.0, 1.0)
        w_recent = 1.0 - t * t * (3.0 - 2.0 * t)
        if seasonal_candidates:
            seasonal_blend = float(np.median(seasonal_candidates))
        else:
            seasonal_blend = recent_val
        pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_blend
    else:
        # Primarily seasonal
        if len(seasonal_candidates) >= 2:
            pred = float(np.median(seasonal_candidates))
        elif len(seasonal_candidates) == 1:
            pred = seasonal_candidates[0]
        else:
            pred = recent_val

    # Safety: ensure finite nonnegative
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, float(np.median(vals)))

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": float(pred)}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
