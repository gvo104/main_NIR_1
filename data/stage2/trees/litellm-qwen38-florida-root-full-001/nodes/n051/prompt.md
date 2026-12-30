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

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "When gap <= 14 and the last observation is materially below or above the exact prior-year same-week value, a conservative 0.7/0.3 blend toward that seasonal reference can correct persistence during seasonal onset or decay. Unlike n011's recency-weighted 3-week average, this triggers only when the prior-year same week disagrees with the last observation, expected to help short-lag cases such as the supplied one without changing ordinary persistence.", "implementation_instructions": "Read task.json for target_end_date and issue_date. Read history.csv, parse date, sort by date, keep rows with date <= issue_date and finite nonnegative admissions. If no rows remain, write 0. Let last_val be the last admissions value and gap=(target_end_date-last_date).days. If gap <= 14, set anchor=target_end_date-364 days. Find ref: use the exact row at anchor if present; otherwise use the nearest row within 7 days, choosing minimum absolute day difference and, on ties, the earlier date. If ref exists, ref > 0, and last_val < 0.75*ref or last_val > 1.25*ref, prediction=0.7*last_val + 0.3*ref; otherwise prediction=last_val. If gap > 14, prediction=last_val. If prediction is not finite or negative, set prediction=0. Fallbacks: missing seasonal reference or ref=0 -> persistence; no rows -> 0; no division by zero because ref > 0 is required.", "rationale": "The diagnostic shows the parent repeats n000 persistence; short_lag shows 2024-11-09=347 is a jump from 101 while the exact prior-year same-week 2023-11-25=701 is available, so the parent may understate the seasonal level.", "title": "Gated seasonal blend for short gaps", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "gap=14, exact prior-year same-week 2023-11-25=701 exists; since 347 < 0.75*701=525.75, the gated blend is selected and prediction is 0.7*347 + 0.3*701 = 453.2."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 407.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Pure persistence (last observation) for one-week-ahead Florida flu admissions.

Mechanism:
- The last observed admissions value in history.csv is used directly as the
  point forecast for target_end_date. This is the simplest possible predictor
  and, per the ancestor path evidence (n000 MAE 407.74), outperforms all
  variants that blend in seasonal analogues or weighted averages.

Applicability:
- Works for any target_lag_days (short or long). When the last observation is
  close to the target (short lag), persistence is a natural one-step-ahead
  forecast. When the lag is long, persistence still provides a reasonable
  baseline that avoids the bias introduced by mismatched seasonal analogues.

Deviations from parent:
- Removed the recency-weighted 3-week average (short-lag branch) and the
  damped seasonal blend (long-lag branch). Both were shown to increase MAE
  relative to pure persistence.

Fallbacks:
- If history.csv is empty or has no valid rows, prediction is 0.0.
- If the last admissions value is not finite or is negative, prediction is 0.0.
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

    if n_rows == 0:
        prediction = 0.0
    else:
        prediction = float(df["admissions"].iloc[-1])

    # Safety: ensure prediction is finite and nonnegative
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
