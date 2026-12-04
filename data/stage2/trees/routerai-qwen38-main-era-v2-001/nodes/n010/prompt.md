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

sample_id: n010. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-b3746e51a2014b0d85df34dfcff5a7f5.py", line 88, in <module>
    main()
  File "/workspace/.stage0-b3746e51a2014b0d85df34dfcff5a7f5.py", line 62, in main
    analog_52 = weighted_analog(dates, values, target_end_date, 52)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-b3746e51a2014b0d85df34dfcff5a7f5.py", line 31, in weighted_analog
    total_weight = weights.sum()
                   ^^^^^^^^^^^
AttributeError: 'Index' object has no attribute 'sum'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-55f0cb17ee254e16beb15ff9ec950c9b.py", line 88, in <module>
    main()
  File "/workspace/.stage0-55f0cb17ee254e16beb15ff9ec950c9b.py", line 62, in main
    analog_52 = weighted_analog(dates, values, target_end_date, 52)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-55f0cb17ee254e16beb15ff9ec950c9b.py", line 31, in weighted_analog
    total_weight = weights.sum()
                   ^^^^^^^^^^^
AttributeError: 'Index' object has no attribute 'sum'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-d0c2f1e8599f457b87ed7d2b7d155fe6.py", line 88, in <module>
    main()
  File "/workspace/.stage0-d0c2f1e8599f457b87ed7d2b7d155fe6.py", line 62, in main
    analog_52 = weighted_analog(dates, values, target_end_date, 52)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-d0c2f1e8599f457b87ed7d2b7d155fe6.py", line 31, in weighted_analog
    total_weight = weights.sum()
                   ^^^^^^^^^^^
AttributeError: 'Index' object has no attribute 'sum'

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""Improved seasonal-analog forecast with exponential decay weighting,
wider capture window, and multi-year analog blending for large-gap targets.

Improvements over parent:
1. Exponential decay weighting (half-life 7 days) instead of flat mean,
   giving more weight to observations closer to the exact 52-week analog point.
2. Wider capture window (±21 days vs ±14 days) to include more data.
3. When 104-week (2-year) analog data is available, blend it with the
   52-week analog to reduce variance from a single anomalous season.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def weighted_analog(
    dates, values, target_date, weeks_back, window_days=21, half_life=7.0
):
    """Compute a weighted seasonal analog at `weeks_back` weeks before target_date."""
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    window = pd.Timedelta(days=window_days)
    mask = (dates >= analog_date - window) & (dates <= analog_date + window)

    if mask.sum() == 0:
        return None

    dist_days = (dates[mask] - analog_date).days.astype(float)
    weights = np.power(0.5, np.abs(dist_days) / half_life)
    total_weight = weights.sum()

    if total_weight == 0:
        return None

    return float(np.dot(values[mask], weights) / total_weight)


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
        alpha = 0.35
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: multi-year weighted seasonal analog
        analog_52 = weighted_analog(dates, values, target_end_date, 52)
        analog_104 = weighted_analog(dates, values, target_end_date, 104)

        if analog_52 is not None and analog_104 is not None:
            # Blend two years of analogs to reduce single-season variance
            base = 0.72 * analog_52 + 0.28 * analog_104
        elif analog_52 is not None:
            base = analog_52
        elif analog_104 is not None:
            base = analog_104
        else:
            # Fallback: use last observed value
            base = values[-1]

        prediction = base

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
