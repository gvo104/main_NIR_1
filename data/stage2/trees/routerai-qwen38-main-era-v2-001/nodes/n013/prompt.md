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

sample_id: n013. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 11275.660255963381. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved seasonal forecasting for weekly US flu hospital admissions.

Key improvements over parent:
1. Trend ratio applied for all gap sizes (not just gap <= 42 days)
2. Weighted geometric mean for trend ratio, weighted by year-ago magnitude
   (ratios from peak-season weeks are more reliable than off-season)
3. Exponentially-weighted seasonal anchor over a 3-week window
4. Recency-weighted recent value for small gaps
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

    # Exponential weighting with 10-day scale, cutoff at 21 days
    w_seasonal = np.exp(-abs_diffs / 10.0)
    w_seasonal[abs_diffs > 21] = 0.0
    if w_seasonal.sum() > 0:
        seasonal = float(np.sum(w_seasonal * vals) / np.sum(w_seasonal))
    else:
        idx = int(np.argmin(abs_diffs))
        seasonal = float(vals[idx])

    seasonal_gap = float(abs_diffs.min())

    # --- Trend ratio estimation via weighted geometric mean ---
    # For each of the most recent weeks, find year-ago counterpart and compute ratio.
    # Weight each ratio by the year-ago value (higher values = more reliable ratio).
    max_lookback = min(12, n)
    log_ratios = []
    ratio_weights = []

    for i in range(n - 1, max(n - 1 - max_lookback, -1), -1):
        rd = dates[i]
        rd_ly = rd - timedelta(days=364)
        dd = np.array([abs((d - rd_ly).days) for d in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= 7 and vals[ci] > 20:
            r = vals[i] / vals[ci]
            if r > 0:
                log_ratios.append(math.log(r))
                ratio_weights.append(float(vals[ci]))

    if len(log_ratios) >= 2:
        lw = np.array(log_ratios)
        rw = np.array(ratio_weights)
        weighted_log_ratio = np.sum(lw * rw) / np.sum(rw)
        trend_ratio = math.exp(float(weighted_log_ratio))
        trend_ratio = float(np.clip(trend_ratio, 0.4, 2.5))
    elif len(log_ratios) == 1:
        trend_ratio = float(np.clip(math.exp(log_ratios[0]), 0.5, 2.0))
    else:
        trend_ratio = 1.0

    # --- Prediction logic ---
    if gap_days <= 14:
        # Recent data is fresh; use recency-weighted average
        n_sm = min(4, n)
        recent = vals[-n_sm:]
        if n_sm >= 2:
            w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
            w = w / w.sum()
            pred = float(np.sum(w * recent))
        else:
            pred = float(recent[0])
    elif seasonal_gap <= 14:
        # Good seasonal match; use trend-adjusted seasonal anchor
        pred = seasonal * trend_ratio
    else:
        # No good seasonal match; fall back to recency-weighted recent level
        n_sm = min(4, n)
        recent = vals[-n_sm:]
        if n_sm >= 2:
            w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
            w = w / w.sum()
            pred = float(np.sum(w * recent))
        else:
            pred = float(recent[0])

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
