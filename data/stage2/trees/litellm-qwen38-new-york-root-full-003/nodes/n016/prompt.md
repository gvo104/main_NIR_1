# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "For gap_days <= 21, the prior-year change from the week matching the latest observation to the target week can capture seasonal ramp. Scaling the current last observation by that prior-year ratio and blending with the prior-year target should reduce MAE on the 28 short-lag origins, especially when current admissions are below the prior-year target and the prior-year ratio is far from 1; it equals the parent blend when the ratio is 1.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, write 0. Compute last_date, gap_days=(target_end_date-last_date).days. If gap_days>21, retain parent medium/long logic unchanged. If gap_days<=21: last=last admissions. target_value=admissions at row closest to target_end_date-364d within 21d, ties earlier; base_value=admissions at row closest to last_date-364d within 21d, ties earlier. If target_value is None, forecast=last. Else if base_value is None or base_value<=0, forecast=0.5*last+0.5*target_value. Else ratio=target_value/base_value; bounded=clip(ratio,0.5,3.0); forecast=0.5*(last*bounded)+0.5*target_value. Force finite and nonnegative, using last if NaN then 0. Write ./working/prediction.json as JSON with key prediction and value forecast. No fitting is used, so execution is deterministic and linear in history length.", "rationale": "In short_lag, the latest row is 2024-11-09,55 after 2024-11-02,15, while calendar rows show 2023-11-11,88 and 2023-11-25,178, so the prior-year corresponding week roughly doubled before the target week. The parent discards the prior-year base week and uses a fixed 50/50 blend of last observation and target prior.", "title": "Prior-year growth scaling for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "short-lag branch: last=55 on 2024-11-09, target_value=178 on 2023-11-25, base_value=88 on 2023-11-11; prediction=0.5*(55*178/88)+0.5*178=144.625."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 306.69714285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Weighted Seasonal Blend forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- Find seasonal_analogue_target: the observation closest to (target_end_date - 364 days).
  If no observation is within 21 days of that date, set to None.
- Three branches based on gap_days:
  - Short lag (gap <= 21): 50/50 blend of last observation and seasonal analogue.
    If no analogue, fall back to last observation (parent logic).
  - Medium lag (22-60): 50/50 blend of mean of last 3 and seasonal analogue.
    If no analogue, fall back to mean of last 3 (parent logic).
  - Long lag (> 60): 70/30 blend favoring seasonal analogue over mean of last 3.
    If no analogue, fall back to closest observation to analogue date (parent logic).
- All forecasts clipped to nonnegative.

Rationale: Blending the recent level with the seasonal analogue hedges between
"the current epidemic level persists" and "last year's pattern repeats."
For long lags where the recent level is from a different season, a 70/30 weight
toward the seasonal analogue is more appropriate.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Find seasonal analogue target
    analogue_date = target_end_date - pd.Timedelta(days=364)
    diffs = (df["date"] - analogue_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]  # Timedelta

    if min_diff <= pd.Timedelta(days=21):
        seasonal_analogue_target = float(df["admissions"].iloc[idx])
    else:
        seasonal_analogue_target = None

    # Branch based on gap_days
    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])
        if seasonal_analogue_target is not None:
            forecast = 0.5 * last_obs + 0.5 * seasonal_analogue_target
        else:
            forecast = last_obs
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    else:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.7 * seasonal_analogue_target + 0.3 * recent_mean
        else:
            # Fallback: parent's original logic for long lag = closest observation to analogue date
            forecast = float(df["admissions"].iloc[idx])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
