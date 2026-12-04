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

sample_id: n007. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-9965d294b2e0421a9513dd3b201e5445.py", line 94, in <module>
    main()
  File "/workspace/.stage0-9965d294b2e0421a9513dd3b201e5445.py", line 48, in main
    distances = (dates[mask] - target_52w).days.abs()
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'Index' object has no attribute 'abs'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-fcf99e6b7d424424afd29c183103d540.py", line 94, in <module>
    main()
  File "/workspace/.stage0-fcf99e6b7d424424afd29c183103d540.py", line 48, in main
    distances = (dates[mask] - target_52w).days.abs()
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'Index' object has no attribute 'abs'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-bce4045c6ca64d268dd7fcb9e1c27349.py", line 94, in <module>
    main()
  File "/workspace/.stage0-bce4045c6ca64d268dd7fcb9e1c27349.py", line 48, in main
    distances = (dates[mask] - target_52w).days.abs()
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'Index' object has no attribute 'abs'

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""Weighted seasonal-analog forecast for weekly US influenza hospital admissions.

Improvements over the parent:
1. Wider seasonal analog window (±4 weeks vs ±2 weeks) with exponential decay
   weighting (sigma=14 days) for smoother, more robust seasonal estimates.
2. Conservative multiplicative trend adjustment using the ratio of recent
   observations to their 52-week-prior counterparts, clipped to [0.85, 1.15]
   to avoid over-correction from noisy off-season ratios.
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
    dates = pd.DatetimeIndex(history["date"])
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 2.0:
        # Short gap: exponential smoothing on recent observations
        alpha = 0.4
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: weighted seasonal analog with trend adjustment
        target_52w = target_end_date - pd.Timedelta(weeks=52)
        window_days = 28  # ±4 weeks

        mask = (dates >= target_52w - pd.Timedelta(days=window_days)) & (
            dates <= target_52w + pd.Timedelta(days=window_days)
        )

        if mask.sum() >= 1:
            distances = (dates[mask] - target_52w).days.abs()
            weights = np.exp(-distances / 14.0)
            seasonal_analog = np.average(values[mask], weights=weights)

            # Conservative trend adjustment via year-over-year ratios
            ratios = []
            ratio_weights = []
            for i in range(n):
                obs_date = dates[i]
                prior_target = obs_date - pd.Timedelta(weeks=52)
                prior_mask = (dates >= prior_target - pd.Timedelta(days=7)) & (
                    dates <= prior_target + pd.Timedelta(days=7)
                )
                if prior_mask.sum() >= 1:
                    prior_val = values[prior_mask].mean()
                    if prior_val > 200 and values[i] > 200:
                        ratio = values[i] / prior_val
                        ratios.append(ratio)
                        mag_weight = min(values[i], prior_val) / 1000.0
                        ratio_weights.append(0.75 ** (n - 1 - i) * mag_weight)

            if len(ratios) >= 4:
                ratios = np.array(ratios)
                ratio_weights = np.array(ratio_weights)
                total_w = ratio_weights.sum()
                if total_w > 0:
                    trend_factor = np.average(ratios, weights=ratio_weights)
                    trend_factor = float(np.clip(trend_factor, 0.85, 1.15))
                    prediction = seasonal_analog * trend_factor
                else:
                    prediction = seasonal_analog
            else:
                prediction = seasonal_analog
        else:
            prediction = values[-1]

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
