# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n018. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d000", "hypothesis": "When flu is in-season and rising, pure persistence underestimates the target because the season is still developing. Scaling the annual analogue by the year-over-year ratio (current_level / last_year_same_time) captures both the seasonal position and the interannual intensity change, yielding a prediction between persistence and the raw analogue.", "implementation_instructions": "1. Load history.csv and task.json as in parent. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 30: (a) Find the observation nearest to (last_obs_date - 365 days); call its value base_last_year. (b) Find the observation nearest to (target_end_date - 365 days); call its value analogue. (c) If base_last_year >= 10: ratio = last_obs_value / base_last_year; prediction = analogue * ratio. (d) Else (base_last_year < 10, denominator too small): prediction = last_obs_value (fallback to persistence). (e) Cap: prediction = min(prediction, max(last_obs_value, analogue)) to prevent runaway. (f) Floor: prediction = max(prediction, 0.0). 4. If lag_days > 30: use the windowed annual analogue (average of all observations within ±14 days of target_end_date - 365; fallback to nearest single observation if window is empty; fallback to 0 if no history). 5. Ensure finite and nonnegative. Write to ./working/prediction.json.", "rationale": "In the short_lag case, recent values show a clear uptrend (2→1→5→12→27→34) while the annual analogue (2023-11-25: 102) represents the seasonal level at the target time. The ratio 34/54≈0.63 indicates this year is milder than last year at the same point, giving a prediction of ~64 that leverages both the current trajectory and the seasonal pattern, rather than ignoring the seasonal context (persistence=34) or ignoring the intensity change (raw analogue=102).", "title": "Ratio-adjusted annual analogue for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "prediction = 102 * (34/54) ≈ 64.2, which is strictly greater than persistence (34) and strictly less than the raw annual analogue (102)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 265.0857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-aware routing: persistence for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30: use persistence (last observation value) since recent momentum
  is the best signal when we're close to the target date.
- If lag_days > 30: use the annual analogue (observation closest to target_end_date - 365 days)
  since no model can reliably extrapolate 23-29 weeks of flu dynamics, but the annual
  pattern provides the most reliable signal.

Rationale: The 28 short-lag (14-day) origins dominate the MAE. For these, the last
observation captures recent momentum better than a poorly-estimated 52-week seasonal
curve (only 1.6-2.6 years of data). For the 7 long-lag origins (161-203 days), the
annual analogue is the most reliable signal since the last observation is too stale.

Deviations from plan: None.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    # Fallback: empty series
    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: persistence (last observation captures recent momentum)
            prediction = float(series.iloc[-1])
        else:
            # Long-lag: annual analogue (closest observation to target - 365 days)
            analogue_target = target_end_date - pd.Timedelta(days=365)
            idx = series.index.get_indexer([analogue_target], method="nearest")[0]
            if idx >= 0:
                prediction = float(series.iloc[idx])
            else:
                prediction = 0.0

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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
