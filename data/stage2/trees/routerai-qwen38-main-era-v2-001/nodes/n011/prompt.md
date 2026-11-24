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

sample_id: n011. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10827.237499372333. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Weighted multi-year seasonal forecasting with adaptive trend adjustment.

Improvements over parent:
1. Wider seasonal matching window (±14 days) eliminates fallback to stale recent values
2. Weighted multi-year seasonal averaging (more weight to recent years) reduces variance
3. Ratio-based trend adjustment limited to gaps ≤ 42 days where it is seasonally reliable
4. Smooth piecewise-linear blending aligned to weekly data cadence (7/14/28 day breakpoints)
5. Exponentially-weighted recent value for better responsiveness to level shifts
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
        """Return index of observation closest to target_date, or None if beyond max_gap."""
        diffs = np.array([(d - target_date).days for d in dates])
        abs_diffs = np.abs(diffs)
        idx = int(np.argmin(abs_diffs))
        if abs_diffs[idx] <= max_gap:
            return idx
        return None

    # --- Seasonal references: same week in each prior year ---
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        idx = find_closest(target_k, max_gap=14)
        if idx is not None:
            seasonal_refs.append((k, float(vals[idx])))

    # --- Recent estimate: exponentially weighted (half-life ~1.5 weeks) ---
    n_recent = min(4, n)
    ew_w = np.array([0.65**i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # --- Build seasonal prediction ---
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        # Weighted average of available seasonal references (recency-weighted)
        if len(seasonal_refs) == 1:
            seasonal_base = seasonal_refs[0][1]
        elif len(seasonal_refs) == 2:
            seasonal_base = 0.7 * seasonal_refs[0][1] + 0.3 * seasonal_refs[1][1]
        else:
            seasonal_base = (
                0.6 * seasonal_refs[0][1]
                + 0.3 * seasonal_refs[1][1]
                + 0.1 * seasonal_refs[2][1]
            )

        # Ratio-based trend adjustment (only reliable when recent data is in
        # a similar seasonal phase to the target, i.e. gap <= 42 days)
        ratio = 1.0
        if gap_days <= 42 and n >= 8:
            n_c = min(5, n)
            recent_d = dates[-n_c:]
            recent_v = vals[-n_c:]
            corr = []
            for rd in recent_d:
                rd_ly = rd - timedelta(days=364)
                idx_c = find_closest(rd_ly, max_gap=10)
                if idx_c is not None:
                    corr.append(float(vals[idx_c]))
            if len(corr) >= 3 and float(np.median(corr)) > 30:
                ratio = float(np.median(recent_v) / np.median(corr))
                ratio = float(np.clip(ratio, 0.35, 2.8))

        seasonal_pred = seasonal_base * ratio

    # --- Final blend: piecewise-linear transition aligned to weekly cadence ---
    if gap_days <= 14:
        # Last 1-2 weeks: recent data is highly informative
        pred = recent_val
    elif gap_days <= 28:
        # 2-4 weeks: transition from recent to seasonal
        w_recent = 1.0 - (gap_days - 14) / 14.0
        pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred
    else:
        # >4 weeks: seasonal pattern dominates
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
