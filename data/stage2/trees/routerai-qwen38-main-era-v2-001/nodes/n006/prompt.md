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

sample_id: n006. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 8450.6. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Seasonal naive with trend adjustment for weekly US flu hospitalization forecasting.

Improves over the naive last-value parent by using the same-week-last-year
observation as the primary forecast when the data gap exceeds two weeks,
with an adaptive trend ratio to account for year-to-year intensity shifts.
A 3-week smoothed recent value serves as fallback or for small gaps.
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

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days

    # Smoothed recent value (up to 3 weeks)
    n_sm = min(3, len(vals))
    smoothed = float(np.mean(vals[-n_sm:]))

    # Seasonal naive: closest observation to target_end_date - 364 days
    target_ly = target_end_date - timedelta(days=364)
    diffs = np.array([abs((d - target_ly).days) for d in dates])
    idx = int(np.argmin(diffs))
    seasonal = float(vals[idx])
    seasonal_gap = float(diffs[idx])

    # Trend adjustment: compare recent weeks to same period last year
    seasonal_adj = seasonal
    if gap_days <= 42 and len(dates) >= 3:
        n_c = min(4, len(dates))
        recent_d = dates[-n_c:]
        recent_v = vals[-n_c:]
        corr = []
        for rd in recent_d:
            rd_ly = rd - timedelta(days=364)
            dd = np.array([abs((d - rd_ly).days) for d in dates])
            ci = int(np.argmin(dd))
            if dd[ci] <= 7:
                corr.append(float(vals[ci]))
        if len(corr) == n_c and float(np.median(corr)) > 20:
            ratio = float(np.median(recent_v) / np.median(corr))
            seasonal_adj = seasonal * float(np.clip(ratio, 0.5, 2.0))

    # Final prediction logic
    if gap_days <= 14:
        # Recent data available; use smoothed last value
        pred = smoothed
    elif seasonal_gap <= 7:
        # Good seasonal match; use (adjusted) seasonal naive
        pred = seasonal_adj
    else:
        # No good seasonal match; fall back to smoothed recent value
        pred = smoothed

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
