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

sample_id: n028. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d000", "hypothesis": "When the influenza season is in a rapid ramp-up phase (recent values trending sharply upward), pure persistence underestimates the target week. Blending the last observation with the prior-year same-week value at 50/50 weight captures the seasonal acceleration, reducing under-prediction on short-lag origins where the target falls in the rising phase of the season.", "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28: compute cand = target_end_date - 364 days. Find the observation nearest to cand (by absolute date difference). Let prior_year_val = that observation's admissions. prediction = 0.5 * last_obs_admissions + 0.5 * prior_year_val. Fallback: if no observation exists within 60 days of cand, use persistence alone (last_obs_admissions). 4. If gap_days > 28: keep the parent's seasonal branch unchanged (max of ±21 days around cand, with existing fallbacks). 5. Clamp to [0, inf), ensure finite, write to ./working/prediction.json. Required inputs: history.csv, task.json. No new dependencies needed.", "rationale": "In the short_lag fixed input, recent admissions rise from 30 to 142 over six weeks while the prior-year same week (2023-11-25) recorded 459 admissions. The parent's persistence predicts 142, which is likely far below the true value given the steep seasonal ramp. The prior-year signal discards no information the parent already has and directly addresses the ramp-up bias.", "title": "Seasonal blend for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction equals 0.5*142 + 0.5*459 = 300.5, which is strictly greater than the parent's persistence value of 142, confirming the seasonal blend branch activates and lifts the forecast."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 559.4. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Prior-year peak-week selection for long-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28: use persistence (last observation's admissions value).
4. If gap_days > 28: compute cand = target_end_date - 364 days.
   Find all observations within ±21 days of cand.
   - If any exist: prediction = max of their admissions values.
   - Fallback 1: widen to ±35 days, take max.
   - Fallback 2: overall median.
   - Fallback 3: 0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
Influenza seasons have a sharp 1-2 week peak. When the target week falls near
the seasonal peak (Nov-Jan), the mean of a ±14-day window dilutes the peak
with lower pre/post values, biasing the forecast downward. Selecting the
maximum observation within ±21 days of target_end_date - 364 days better
estimates the peak-week level, reducing under-prediction on long-lag origins
whose target coincides with the seasonal peak.

Deviation from parent: The parent uses the MEAN of observations within ±14 days
of the prior-year date. This version uses the MAX within ±21 days, which better
captures the sharp peak of influenza seasons. The window is also slightly wider
(±21 vs ±14) to ensure the peak week is captured even with date misalignment.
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
            # Seasonal branch: use prior-year peak-week max
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: max of all observations within ±21 days of cand
            mask_21 = diff <= pd.Timedelta(days=21)
            if mask_21.any():
                prediction = float(df.loc[mask_21, "admissions"].max())
            else:
                # Fallback 1: widen to ±35 days, take max
                mask_35 = diff <= pd.Timedelta(days=35)
                if mask_35.any():
                    prediction = float(df.loc[mask_35, "admissions"].max())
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
