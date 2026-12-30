# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n053. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d001", "hypothesis": "When the last observation exceeds 2x the median of the preceding 4 observations, it is likely a spike or rapid onset where pure persistence over-predicts the next week. Blending 50/50 with the recent median reduces over-prediction on spike weeks while leaving normal weeks unchanged (condition not met). Expected effect: reduces MAE on the subset of short-lag origins where a spike occurs, with zero effect on the majority where the condition is not met.", "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days. If target_lag_days <= 14: if n_rows >= 5, compute med = median of the 4 observations immediately before the last. If last > 2*med: prediction = 0.5*last + 0.5*med. Else: prediction = last. If n_rows < 5: prediction = last (fallback). If target_lag_days > 14: use the parent's logic (0.92*last + 0.08*analogue, or persistence if n_rows<53). Ensure prediction is finite and nonnegative. Required inputs: history.csv, task.json. Fallback for n_rows<5: pure persistence.", "rationale": "The short_lag case shows last=347 with preceding 4 values [17,135,113,101] (median=107, ratio=3.24>2). This is a clear spike relative to the recent level. n011's unconditional weighted average (MAE 512.27) failed because it smoothed all weeks; a conditional approach only activates on extreme jumps, preserving persistence on the ~90% of weeks where it is correct.", "title": "Conditional spike damping for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Short-lag branch (lag=14). Last=347 (2024-11-09), preceding 4 median=median([17,135,113,101])=107. 347>2*107=214, so spike damping triggers. Prediction=0.5*347+0.5*107=227."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 406.78742857142856. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Persistence with minimal seasonal nudge (long-lag only).

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence — prediction equals the
  last observed admission value. This preserves the most recent signal without
  introducing smoothing bias.
- Long-lag (target_lag_days > 14): A very light seasonal blend of
  0.92 * last_observation + 0.08 * annual_analogue, where the annual analogue
  is the observation closest in date to (target_end_date - 364 days). The
  0.08 weight provides a small correction toward the seasonal norm without
  the large bias seen in heavier blends. Falls back to pure persistence if
  fewer than 53 rows are available.

Rationale: The parent (0.6/0.4 blend) achieved MAE 512.27. A full annual
analogue (n004) increased MAE to 416.54, implying the analogue carries some
signal but is too strong at higher weights. Reducing the weight to 0.08 keeps
the prediction close to persistence while allowing a small seasonal adjustment.

Control check:
  target_end_date = 2024-11-16, last_obs = 266 (2024-04-27),
  analogue_date = 2023-11-17, closest row = 2023-11-18 (admissions=652),
  prediction = 0.92*266 + 0.08*652 = 244.72 + 52.16 = 296.88.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - df["date"].iloc[-1]).days

    if target_lag_days <= 14:
        # Short-lag: pure persistence
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: very light seasonal blend
        recent = float(df["admissions"].iloc[-1])
        if n_rows >= 53:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            analogue = float(df.loc[min_diff_idx, "admissions"])
            prediction = 0.92 * recent + 0.08 * analogue
        else:
            # Fallback: persistence if insufficient history for analogue
            prediction = recent

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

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
