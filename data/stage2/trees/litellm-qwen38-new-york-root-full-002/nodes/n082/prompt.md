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

sample_id: n082. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d000", "hypothesis": "For h<=4, persistence discards the prior-year change over the same short interval. Multiplying the last value by a clipped previous-year ratio (target analogue / last analogue) should reduce MAE when the current season is following a prior-year rise or fall, especially at 14-day leads where onset trend is strongest.", "implementation_instructions": "Load task.json and history.csv; sort by date. If history is empty write 0. Let last_date, last_val be the final row. h=max(1, round((target_end_date-last_date).days/7)). If h<=4: a=last_date-364 days, b=target_end_date-364 days. For a and b choose the row with minimum absolute day difference; treat as missing if >21 days. Let x be value at a and y value at b. If both exist and x>0: m=y/x; m=clip(m,0.5,2.0); forecast=last_val*m. Otherwise forecast=last_val. If h>4: keep parent single-point annual analogue: analogue=target_end_date-364 days; forecast=closest row value, fallback last_val. Missing prior-year rows, zero x, or nonfinite m use m=1. Tie on distance choose earliest date. Clip forecast to max(0, forecast) and write JSON.", "rationale": "The diagnostic flags repeated predictions vs n008; short_lag shows 2024-11-09=55 while 2023-11-11=88 and 2023-11-25=178, a prior-year 14-day doubling that parent persistence ignores.", "title": "Short-lag prior-year interval multiplier", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "h=2 short branch; multiplier 178/88=2.023 clipped to 2.0, so forecast=55*2.0=110.0, not parent/n008 55."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Single-point annual analogue revert for long-lag forecasting of weekly NY influenza
hospital admissions.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag): use persistence (forecast = last observed admissions).
- If h > 4 (long-lag):
    a) Compute analogue_date = target_end_date - 364 days.
    b) Find the single row in history with minimum |date_i - analogue_date|.
    c) Set forecast to that row's admissions value.
- Fallback: if history is empty, forecast = 0.
- Clip: forecast = max(0, forecast).

Rationale: The parent (n019) used an inverse-distance weighted average over a
±21-day window around the annual analogue date. The hypothesis is that averaging
over neighboring weeks biases the forecast toward a different phase of the
seasonal curve. The single closest observation to the analogue date is a less
biased point estimate. This direction reverts to the single-point approach used
by n008, which scored 349.74 MAE vs. the parent's 350.97 on the same 35 origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        admissions = history["admissions"].values.astype(float)

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Persistence: use last observed value
            forecast = float(admissions[-1])
        else:
            # Single-point annual analogue
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Compute absolute day differences for all observations
            date_diffs = (history["date"] - analogue_date).abs()
            diff_days = date_diffs.dt.days

            # Find the single closest observation to the analogue date
            idx = diff_days.idxmin()
            forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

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
