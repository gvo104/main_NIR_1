# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n049. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 8796.327134407176. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved flu admissions forecasting with season-level YoY ratio and adaptive blending.

Key improvements over parent:
1. Season-level ratio: compares median activity levels of consecutive flu seasons
   for more stable year-over-year scaling, especially when the gap is large
2. Wider Gaussian-weighted seasonal window (±3 weeks) for smoother seasonal base
3. Adaptive ratio blending: season-level ratio dominates for large gaps where
   week-level ratios from the previous season are less relevant
4. Peak-shift detection adjusts seasonal reference timing for multi-year lookback
5. Merged season blocks handle small data gaps within a season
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

    # --- Identify flu seasons (contiguous blocks above adaptive threshold) ---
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

    # --- Season-level ratio ---
    season_ratio = 1.0
    if len(seasons) >= 2:
        s1 = seasons[-1]
        s2 = seasons[-2]
        level1 = float(np.median(vals[s1[0] : s1[1] + 1]))
        level2 = float(np.median(vals[s2[0] : s2[1] + 1]))
        if level2 > 50:
            season_ratio = level1 / level2
            season_ratio = float(np.clip(season_ratio, 0.3, 3.0))

    # --- Week-level ratio (last up to 8 weeks vs year-ago) ---
    week_ratios = []
    n_c = min(8, n)
    for i in range(n_c):
        rd = dates[-(i + 1)]
        rv = vals[-(i + 1)]
        rd_ly = rd - timedelta(days=364)
        idx_c = find_closest(rd_ly, max_gap=10)
        if idx_c is not None and vals[idx_c] > 50:
            week_ratios.append(float(rv) / float(vals[idx_c]))

    week_ratio = 1.0
    if len(week_ratios) >= 2:
        week_ratio = float(np.median(week_ratios))
        week_ratio = float(np.clip(week_ratio, 0.3, 3.0))

    # --- Adaptive ratio: blend season and week ratios based on gap ---
    if len(seasons) >= 2:
        if gap_days > 90:
            ratio = 0.7 * season_ratio + 0.3 * week_ratio
        elif gap_days > 42:
            ratio = 0.5 * season_ratio + 0.5 * week_ratio
        elif gap_days > 14:
            ratio = 0.3 * season_ratio + 0.7 * week_ratio
        else:
            ratio = week_ratio
    else:
        ratio = week_ratio
    ratio = float(np.clip(ratio, 0.3, 3.0))

    # --- Peak-shift detection for multi-year references ---
    peak_shift = 0
    if len(seasons) >= 2:
        s1 = seasons[-1]
        s2 = seasons[-2]
        peak1 = s1[0] + int(np.argmax(vals[s1[0] : s1[1] + 1]))
        peak2 = s2[0] + int(np.argmax(vals[s2[0] : s2[1] + 1]))
        shift_weeks = (dates[peak1] - dates[peak2]).days / 7.0
        peak_shift = int(round(float(np.clip(shift_weeks, -3.0, 3.0))))

    # --- Seasonal references with Gaussian-weighted local smoothing ---
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        # Apply peak shift only for k >= 2 (k=1 is the most direct comparison)
        if k >= 2 and peak_shift != 0:
            target_k = target_k + timedelta(weeks=peak_shift)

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

    # --- Build seasonal prediction ---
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
            seasonal_base = 0.6 * seasonal_refs[0][1] + 0.4 * seasonal_refs[1][1]
        else:
            seasonal_base = (
                0.5 * seasonal_refs[0][1]
                + 0.3 * seasonal_refs[1][1]
                + 0.2 * seasonal_refs[2][1]
            )

        seasonal_pred = seasonal_base * ratio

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
        t = np.clip((gap_days - 7) / 28.0, 0.0, 1.0)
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
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
