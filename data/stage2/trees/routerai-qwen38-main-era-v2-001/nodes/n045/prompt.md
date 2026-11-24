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

sample_id: n045. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 17760.070000000003. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Multi-year pooled seasonal analog with proximity and recency weighting.

Improvement over parent: Instead of computing separate 52-week and 104-week
analogs and blending with fixed 72/28 weights, this pools all available annual
observations (up to 4 years) into a single weighted estimate. Each observation
is weighted by both its proximity to the seasonal analog date (half-life 10 days,
window 28 days) and its recency (decay 0.70 per year). This yields a more
robust, data-efficient forecast that adapts naturally to the amount of history
available (1-3 years) and avoids the fixed-blend bias of the parent.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 3.0:
        # Short gap: exponential smoothing on recent observations
        lookback = min(n, 8)
        recent = values[-lookback:]
        alpha = 0.40
        level = recent[-1]
        for i in range(len(recent) - 2, -1, -1):
            level = alpha * recent[i] + (1.0 - alpha) * level
        prediction = level
    else:
        # Large gap: pooled multi-year seasonal analog
        all_w = []
        all_v = []

        for weeks_back in [52, 104, 156, 208]:
            analog_date = target_end_date - pd.Timedelta(weeks=weeks_back)
            window = pd.Timedelta(days=28)
            mask = (dates >= analog_date - window) & (dates <= analog_date + window)

            if mask.sum() == 0:
                continue

            dist_days = np.abs(
                np.asarray((dates[mask] - analog_date).days, dtype=float)
            )
            # Proximity weight: half-life 10 days
            prox_w = np.power(0.5, dist_days / 10.0)
            # Recency weight: decay 0.70 per year back
            recency_w = np.power(0.70, (weeks_back - 52) / 52.0)

            combined = prox_w * recency_w
            all_w.extend(combined.tolist())
            all_v.extend(values[mask].tolist())

        if all_w:
            all_w_arr = np.array(all_w, dtype=float)
            all_v_arr = np.array(all_v, dtype=float)
            total_w = float(all_w_arr.sum())
            if total_w > 0:
                prediction = float(np.dot(all_v_arr, all_w_arr) / total_w)
            else:
                prediction = float(values[-1])
        else:
            # Fallback: no analog data available
            prediction = float(values[-1])

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
