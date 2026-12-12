# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n060. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d000", "hypothesis": "When gap_days <= 28, the parent's last-value persistence assumes the admissions level is flat over the horizon and discards recent slope. A damped OLS trend on the last up to six weekly observations should reduce short-lag MAE when the last several weeks are consistently rising or falling, because it moves the point estimate in the observed direction while the 0.5 shrinkage limits overshoot. This also makes short-lag predictions depend on each origin's recent path rather than repeating a static estimate.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If issue_date is present, keep rows with date <= issue_date. If no rows remain, write 0. Let last_date and last_val be the final row, gap_days=(target_end_date-last_date).days, and horizon_weeks=max(0.0, gap_days/7.0). If gap_days <= 28: take the last m=min(6, len(df)) rows. Compute x=(date-last_date).days/7.0 and y=admissions. If m>=2, compute x_mean and y_mean; var_x=sum((x-x_mean)^2). If var_x>0 and finite, slope=sum((x-x_mean)*(y-y_mean))/var_x, otherwise slope=0. If slope is finite, prediction=last_val + 0.5*slope*horizon_weeks, otherwise prediction=last_val. If gap_days > 28: use the parent fallback: cand=target_end_date-364 days; prediction=mean of admissions within +/-14 days of cand, else mean within +/-28 days, else median of all admissions, else 0. Clamp to 0 and require finite. Write ./working/prediction.json with the prediction number. Deterministic and O(rows).", "rationale": "The validation set has 28 short-lag origins, and the supplied short_lag recent rows include 2024-10-05=30, 2024-10-19=70, and 2024-11-09=142, showing recent upward movement that the parent's persistence value 142 does not use.", "title": "Damped OLS trend for short-lag persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-10-19", "2024-11-09"], "expected": "gap_days=14 selects the damped-trend branch; the six supplied recent rows have a positive OLS slope, so the forecast for 2024-11-23 is greater than the last observed value 142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0457142857142. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Mean-based prior-year window for long-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28: use persistence (last observation's admissions value).
4. If gap_days > 28: compute cand = target_end_date - 364 days.
   Find all observations within ±14 days of cand.
   - If any exist: prediction = arithmetic mean of their admissions values.
   - Fallback 1: widen to ±28 days, take mean.
   - Fallback 2: overall median of all admissions.
   - Fallback 3: 0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
The parent uses the MAX of observations within ±21 days of the prior-year date,
which selects the single highest week and introduces upward bias when the target
week does not coincide exactly with the prior-year peak. The arithmetic mean of
observations within ±14 days provides a more stable central-tendency estimate,
as evidenced by n005's lower MAE (516.0 vs 559.4).

Deviation from parent: Replaced max(±21 days) with mean(±14 days), and fallback
widened from ±35 to ±28 days (also using mean instead of max).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Persistence: recent data is fresh enough to use directly
            prediction = last_obs_admissions
        else:
            # Seasonal branch: use prior-year mean window
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±14 days of cand
            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                # Fallback 1: widen to ±28 days, take mean
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
