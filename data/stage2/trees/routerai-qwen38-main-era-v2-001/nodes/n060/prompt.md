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

sample_id: n060. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7419.358513270454. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved seasonal forecasting with robust trend estimation and 3-tier gap handling.

Key improvements over parent:
1. 3-tier gap handling: direct last value (≤7d), blend recent+seasonal (8-21d), seasonal anchor (>21d)
2. Robust trend: weighted median when ≥5 ratios available, weighted mean otherwise
3. Stronger shrinkage toward 1.0 (lambda=0.65) to reduce variance from noisy ratio estimates
4. Narrower clip range [0.65, 1.45] for final trend ratio to avoid extreme predictions
5. Wider seasonal anchor window (35d cutoff, sigma=14) for smoother, more stable base
6. Limit trend ratios to most recent 15 for recency focus and to avoid stale dynamics
7. Higher weight on direct 2-year ratio when seasonal_2y is well-matched (0.55 vs 0.5)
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

    # --- Seasonal anchor: weighted average near target - 364 days ---
    target_ly = target_end_date - timedelta(days=364)
    abs_diffs = np.array([abs((d - target_ly).days) for d in dates])
    w_seasonal = np.exp(-abs_diffs / 14.0)
    w_seasonal[abs_diffs > 35] = 0.0
    if w_seasonal.sum() > 0:
        seasonal = float(np.sum(w_seasonal * vals) / np.sum(w_seasonal))
    else:
        idx = int(np.argmin(abs_diffs))
        seasonal = float(vals[idx])
    seasonal_gap = float(abs_diffs.min())

    # --- 2-year-ago seasonal for direct trend ---
    target_2y = target_end_date - timedelta(days=728)
    abs_diffs_2y = np.array([abs((d - target_2y).days) for d in dates])
    w_2y = np.exp(-abs_diffs_2y / 14.0)
    w_2y[abs_diffs_2y > 35] = 0.0
    if w_2y.sum() > 0:
        seasonal_2y = float(np.sum(w_2y * vals) / np.sum(w_2y))
        seasonal_2y_gap = float(abs_diffs_2y.min())
    else:
        seasonal_2y = None
        seasonal_2y_gap = 999

    # --- Season-matched YoY ratios (limited to most recent 15) ---
    target_doy = target_end_date.timetuple().tm_yday
    log_ratios = []
    ratio_weights = []

    for i in range(n):
        rd = dates[i]
        rd_ly = rd - timedelta(days=364)
        dd = np.array([abs((d - rd_ly).days) for d in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= 7 and vals[ci] > 50:
            r = vals[i] / vals[ci]
            if 0.1 < r < 10.0:
                rd_doy = rd.timetuple().tm_yday
                doy_diff = abs(rd_doy - target_doy)
                doy_diff = min(doy_diff, 365 - doy_diff)
                season_w = math.exp(-(doy_diff**2) / (2 * 60**2))
                mag_w = min(vals[ci], 5000.0) / 5000.0
                recency_w = math.exp(-(n - 1 - i) / 40.0)
                total_w = season_w * mag_w * recency_w
                if total_w > 0.01:
                    log_ratios.append(math.log(r))
                    ratio_weights.append(total_w)

    # Limit to most recent 15 ratios for recency focus
    if len(log_ratios) > 15:
        log_ratios = log_ratios[-15:]
        ratio_weights = ratio_weights[-15:]

    # Robust trend estimation
    if len(log_ratios) >= 5:
        # Weighted median for robustness against outliers
        lw = np.array(log_ratios)
        rw = np.array(ratio_weights)
        order = np.argsort(lw)
        lw_sorted = lw[order]
        rw_sorted = rw[order]
        cum_w = np.cumsum(rw_sorted)
        median_idx = int(np.searchsorted(cum_w, cum_w[-1] / 2.0))
        median_idx = min(median_idx, len(lw_sorted) - 1)
        raw_trend = math.exp(float(lw_sorted[median_idx]))
    elif len(log_ratios) >= 2:
        lw = np.array(log_ratios)
        rw = np.array(ratio_weights)
        raw_trend = math.exp(float(np.sum(lw * rw) / np.sum(rw)))
    elif len(log_ratios) == 1:
        raw_trend = math.exp(log_ratios[0])
    else:
        raw_trend = 1.0

    # Direct 2-year ratio
    if seasonal_2y is not None and seasonal_2y > 50:
        direct_ratio = float(np.clip(seasonal / seasonal_2y, 0.3, 3.0))
    else:
        direct_ratio = None

    # Combine trend estimates
    if direct_ratio is not None:
        if seasonal_2y_gap <= 14:
            combined = 0.55 * direct_ratio + 0.45 * raw_trend
        else:
            combined = 0.35 * direct_ratio + 0.65 * raw_trend
    else:
        combined = raw_trend

    # Shrinkage toward 1.0 (reduces variance from noisy estimates)
    trend_ratio = 1.0 + 0.65 * (combined - 1.0)
    trend_ratio = float(np.clip(trend_ratio, 0.65, 1.45))

    # --- Prediction logic: 3-tier gap handling ---
    if gap_days <= 7:
        # Very fresh data: use last value directly
        pred = float(vals[-1])
    elif gap_days <= 21:
        # Moderate gap: blend recent level with seasonal prediction
        n_sm = min(3, n)
        recent = vals[-n_sm:]
        w_rec = np.array([0.5, 0.3, 0.2])[:n_sm]
        w_rec = w_rec / w_rec.sum()
        recent_pred = float(np.sum(w_rec * recent))
        seasonal_pred = seasonal * trend_ratio
        if gap_days <= 14:
            blend_w = 0.6
        else:
            blend_w = 0.4
        pred = blend_w * recent_pred + (1.0 - blend_w) * seasonal_pred
    else:
        # Large gap: rely on seasonal anchor with trend adjustment
        if seasonal_gap <= 21:
            pred = seasonal * trend_ratio
        else:
            # No good seasonal match: fall back to recent level
            n_sm = min(4, n)
            recent = vals[-n_sm:]
            w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
            w = w / w.sum()
            pred = float(np.sum(w * recent))

    pred = max(0.0, pred)

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
