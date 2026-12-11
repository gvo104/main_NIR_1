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

sample_id: n013. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "Influenza seasons have a sharp 1-2 week peak. When the target week falls near the seasonal peak (Nov-Jan), the mean of a ±14-day window dilutes the peak with lower pre/post values, biasing the forecast downward. Selecting the maximum observation within ±21 days of target_end_date − 364 days better estimates the peak-week level. Expected effect: reduces under-prediction on long-lag origins whose target coincides with the seasonal peak.", "implementation_instructions": "1. Read history.csv and task.json. 2. Compute gap_days. 3. If gap_days <= 28: use the same exponentially weighted 4-week average as direction 1 (or persistence if fewer than 2 observations). 4. If gap_days > 28: compute cand = target_end_date − 364 days. Find all observations within ±21 days of cand. If any exist, prediction = max of their admissions values. Fallback 1: widen to ±35 days, take max. Fallback 2: overall median. Fallback 3: 0. 5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.", "rationale": "The long_lag fixed input has target_end_date 2024-11-16 (prior-year date 2023-11-16). The calendar row 2023-11-18 shows 360 admissions while 2023-11-11 (from the short_lag calendar) shows 231 — a sharp rise. A ±14-day mean would blend these, but the peak-week value (360) is the better point estimate for a week at or near the peak.", "title": "Prior-year peak-week selection for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "The prior-year candidate date is 2023-11-16. The observation on 2023-11-18 (360 admissions) falls within ±21 days. The prediction should equal 360 (the max in the window), which is higher than the parent's window mean that would include lower surrounding weeks."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0457142857142. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week prior-year window for long-lag seasonal estimate.

Mechanism:
1. Compute gap_days = (target_end_date - last_observation_date).days.
2. If gap_days <= 28: use persistence (last observation's admissions value).
3. If gap_days > 28: compute cand = target_end_date - 364 days, then take
   the mean of all observations within ±14 days of cand.
   Fallback: widen to ±28 days and take mean; if still none, use overall
   median; if history empty, prediction = 0.
4. Clamp to nonnegative finite.

Applicability:
- Short-lag origins (gap <= 28 days): recent data is fresh, so the last
  observation is a reasonable point forecast (persistence).
- Long-lag origins (gap > 28 days): recent data is stale (months old),
  so we rely on the prior-year seasonal signal. Averaging a ±14-day window
  around the same-week-last-year date reduces variance compared to the
  parent's single-nearest-week pick, smoothing out single-week anomalies.

Deviation from parent: The parent always selects the single nearest
observation to target_end_date - 364 (within 7 days). This version adds
a persistence branch for short-lag origins and replaces the single-point
seasonal estimate with a window mean (±14 days), directly targeting the
variance reduction hypothesis for the 7 long-lag origins.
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
            # Seasonal branch: use prior-year window mean
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±14 days of cand
            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                # Fallback 1: widen to ±28 days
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
