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

sample_id: n014. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d000", "hypothesis": "At 14-day lags (28 of 35 origins), the target is two weeks after the last released week. Parent persistence uses only the last level and discards the prior-year seasonal slope between the comparable last week and target week. If the current season is a scaled version of the prior season, last_obs * (prior_target / prior_last) uses both current level and seasonal slope, and should reduce MAE when both prior-year anchors exist and prior_last is nonzero; otherwise it falls back to parent persistence.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date; keep rows with date <= issue_date. Let last_date=max(date), lag=(target_end_date-last_date).days. If lag <= 21: last=admissions at last_date. Find p_target as the admissions value closest to target_end_date - 364 days with abs date diff <= 7 days; find p_last closest to last_date - 364 days within 7 days. If last > 0, p_last > 0, and p_target is found: factor = min(4.0, max(0.25, p_target / p_last)); prediction = last * factor. Else prediction = last. If lag > 21: use the parent long branch: prediction = closest value to target_end_date - 364 days within 7 days, else median(admissions); if history is empty prediction=0. Clamp prediction to max(0.0, prediction) and replace nonfinite values with 0. Write ./working/prediction.json.", "rationale": "short_lag supplies 2024-11-09=55, 2023-11-11=88, and 2023-11-25=178; the parent's lag<=21 branch would output 55 and ignore the prior-year 88 to 178 progression.", "title": "Short-lag multiplicative seasonal-ratio forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "lag=14 enters the short seasonal-ratio branch; last=55, p_last=88, p_target=178, so prediction=55*(178/88)=111.25."}}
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
Lag-adaptive forecast: persistence for short lags, seasonal naive for long lags.

Mechanism:
  1. Compute lag = (target_end_date - last_observation_date).days.
  2. If lag <= 21: use the last observed admissions value (persistence).
     Rationale: during an active flu season, admissions evolve gradually
     week-to-week, so the most recent observation is a strong predictor
     for the near-future target week.
  3. If lag > 21: use the prior-year same-week value (seasonal naive).
     Rationale: when the last observation is stale (more than 3 weeks
     before the target), it no longer reflects the target week's seasonal
     position, so the annual analogue is more informative.
  4. Fallback: if no observation is within 7 days of the analogue date
     (target_end_date - 364 days), use the median of all observations.

Applicability: Works for all 35 rolling origins. History spans at least
2 full flu seasons, ensuring prior-year data is always available for the
seasonal naive branch.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Get the most recent observation date
    last_obs_date = history["date"].max()

    # Compute lag in days between last observation and target
    lag = (target_end_date - last_obs_date).days

    if lag <= 21:
        # Persistence branch: use the last observed admissions value
        prediction = float(history.loc[history["date"].idxmax(), "admissions"])
    else:
        # Seasonal naive branch: find the prior-year same-week value
        analogue_date = target_end_date - pd.Timedelta(days=364)
        history["diff"] = (history["date"] - analogue_date).abs()
        mask = history["diff"] <= pd.Timedelta(days=7)

        if mask.any():
            closest_idx = history["diff"][mask].idxmin()
            prediction = float(history.loc[closest_idx, "admissions"])
        else:
            # Fallback: median of all observations
            prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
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
