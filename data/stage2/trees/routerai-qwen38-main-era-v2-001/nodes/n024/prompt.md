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

sample_id: n024. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6806.506184599414. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved weekly US flu admissions forecasting with local smoothing and robust trend.

Key improvements over parent:
1. Center-weighted local smoothing (±2 weeks) around each seasonal reference
   reduces single-week noise in the seasonal base
2. Median-of-individual-ratios trend adjustment (vs. ratio-of-medians) is
   more robust to individual outlier weeks
3. Smoothstep blending between recent and seasonal components provides a
   more natural transition than piecewise-linear
4. Linear trend extrapolation for short-gap forecasts captures momentum
5. Conservative outlier capping on seasonal references prevents one bad
   year from dominating the forecast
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

    # --- Seasonal references with center-weighted local smoothing ---
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        offsets = [-14, -7, 0, 7, 14]
        window_vals = []
        window_weights = []
        for off in offsets:
            t = target_k + timedelta(days=off)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                window_vals.append(float(vals[idx]))
                window_weights.append(1.0 / (1.0 + abs(off) / 7.0))
        if window_vals:
            w = np.array(window_weights)
            w = w / w.sum()
            seasonal_refs.append((k, float(np.dot(w, window_vals))))

    # --- Recent estimates ---
    n_recent = min(4, n)
    recent_vals = vals[-n_recent:]
    recent_dates = dates[-n_recent:]

    # Exponentially weighted recent value (half-life ~2 weeks)
    ew_w = np.array([0.72**i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_ew = float(np.dot(ew_w, recent_vals))

    # Linear trend extrapolation
    if n_recent >= 3:
        x = np.array([(d - last_date).days for d in recent_dates], dtype=float)
        if np.ptp(x) > 0:
            coeffs = np.polyfit(x, recent_vals.astype(float), 1)
            recent_trend = max(0.0, float(np.polyval(coeffs, gap_days)))
        else:
            recent_trend = float(recent_vals[-1])
    else:
        recent_trend = float(recent_vals[-1])

    # Combine: trend matters more for short gaps
    if gap_days <= 14:
        recent_val = 0.4 * recent_trend + 0.6 * recent_ew
    elif gap_days <= 28:
        recent_val = 0.2 * recent_trend + 0.8 * recent_ew
    else:
        recent_val = recent_ew

    # --- Build seasonal prediction ---
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        # Conservative outlier capping on seasonal references
        ref_values = np.array([v for _, v in seasonal_refs])
        if len(ref_values) >= 2:
            med = float(np.median(ref_values))
            mad = float(np.median(np.abs(ref_values - med)))
            if mad > 10:
                capped = []
                for k, v in seasonal_refs:
                    if abs(v - med) > 2.5 * mad:
                        capped.append((k, med + np.sign(v - med) * 1.5 * mad))
                    else:
                        capped.append((k, v))
                seasonal_refs = capped

        # Recency-weighted average of seasonal references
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

        # Robust trend adjustment: median of individual YoY ratios
        ratio = 1.0
        if gap_days <= 56 and n >= 10:
            n_c = min(4, n)
            recent_d = dates[-n_c:]
            recent_v = vals[-n_c:]
            ratios = []
            for rd, rv in zip(recent_d, recent_v):
                rd_ly = rd - timedelta(days=364)
                idx_c = find_closest(rd_ly, max_gap=10)
                if idx_c is not None and float(vals[idx_c]) > 20:
                    ratios.append(float(rv) / float(vals[idx_c]))
            if len(ratios) >= 2:
                ratio = float(np.median(ratios))
                ratio = float(np.clip(ratio, 0.4, 2.5))

        seasonal_pred = seasonal_base * ratio

    # --- Final blend with smoothstep transition ---
    if gap_days <= 7:
        pred = recent_val
    elif gap_days <= 35:
        # Smoothstep: w_recent=1 at gap=7, w_recent=0 at gap=35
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
