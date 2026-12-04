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

sample_id: n053. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10313.972747011136. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved weekly US influenza hospital admission forecasting.

Improvements over parent:
1. Wider seasonal window (±1 week per prior year) for more robust seasonal estimates
2. Extended to 4 prior years with adjusted recency weights
3. Slightly faster EW decay (0.75) for recent component stability
4. Small trend projection component (5% weight) for moderate gaps
5. More robust ratio: wider window (8 weeks), outlier filtering, trimmed median
6. Slightly faster seasonal decay (tau=25) to trust seasonality more at moderate gaps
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

    # --- Seasonal references with wider window (±1 week) ---
    seasonal_refs = []
    for k in range(1, 5):  # Up to 4 prior years
        target_k = target_end_date - timedelta(days=364 * k)
        week_vals = []
        week_weights = []
        for offset, wt in [(-7, 0.2), (0, 0.6), (7, 0.2)]:
            t = target_k + timedelta(days=offset)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                week_vals.append(float(vals[idx]))
                week_weights.append(wt)
        if week_vals:
            w_arr = np.array(week_weights)
            w_arr = w_arr / w_arr.sum()
            seasonal_refs.append(float(np.dot(w_arr, week_vals)))

    # --- Recent estimate: EW of last 6 weeks ---
    n_recent = min(6, n)
    decay = 0.75
    ew_w = np.array([decay**i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # --- Trend estimate from last 6 weeks ---
    n_trend = min(6, n)
    if n_trend >= 4:
        x = np.arange(n_trend, dtype=float)
        y = vals[-n_trend:]
        coeffs = np.polyfit(x, y, 1)
        slope = coeffs[0]
        weeks_forward = max(0.0, gap_days / 7.0)
        trend_val = y[-1] + slope * weeks_forward
        trend_val = max(0.0, float(trend_val))
    else:
        trend_val = recent_val

    # --- Seasonal prediction with level adjustment ---
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        # Recency-weighted average of prior years
        w_years = np.array([0.40, 0.28, 0.20, 0.12])[: len(seasonal_refs)]
        w_years = w_years / w_years.sum()
        seasonal_base = float(np.dot(w_years, seasonal_refs))

        # Level adjustment via individual week ratios
        ratio = 1.0
        if gap_days <= 90 and n >= 10:
            ratios = []
            n_c = min(8, n)
            for i in range(n_c):
                rd = dates[-(i + 1)]
                rd_ly = rd - timedelta(days=364)
                idx_c = find_closest(rd_ly, max_gap=10)
                if idx_c is not None and vals[idx_c] > 100 and vals[-(i + 1)] > 100:
                    r = float(vals[-(i + 1)] / vals[idx_c])
                    if 0.25 < r < 4.0:
                        ratios.append(r)
            if len(ratios) >= 3:
                ratios_arr = np.array(ratios)
                # Trimmed mean for robustness
                if len(ratios_arr) >= 5:
                    sorted_r = np.sort(ratios_arr)
                    trimmed = sorted_r[1:-1]
                    ratio = float(np.median(trimmed))
                else:
                    ratio = float(np.median(ratios_arr))
                ratio = float(np.clip(ratio, 0.5, 2.0))

        seasonal_pred = seasonal_base * ratio

    # --- Blending with trend component ---
    tau = 25.0
    w_recent = float(np.exp(-gap_days / tau))
    w_recent = min(w_recent, 0.95)

    # Trend weight: only meaningful when gap is moderate (7-90 days)
    if 7 <= gap_days <= 90:
        w_trend = 0.05
    else:
        w_trend = 0.0

    w_seasonal = 1.0 - w_recent - w_trend
    if w_seasonal < 0:
        w_seasonal = 0.0
        w_recent = 1.0 - w_trend

    pred = w_recent * recent_val + w_seasonal * seasonal_pred + w_trend * trend_val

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
