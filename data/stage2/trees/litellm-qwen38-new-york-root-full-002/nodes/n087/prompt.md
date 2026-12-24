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

sample_id: n087. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d001", "hypothesis": "For the 7 long-lag origins (161-203 day gap), averaging all observations within +/-14 days of the seasonal analogue date (target_end_date - 364 days) provides a more robust estimate of the seasonal level than a single observation, reducing the impact of week-to-week noise at that calendar position while preserving the seasonal signal.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv. 2. Parse dates; sort history by date. 3. If history is empty, write prediction 0.0 and return. 4. Compute gap_days = (target_end_date - last_observation_date).days. 5. If gap_days <= 21: forecast = float(last observation's admissions value). 6. Else: compute analogue_date = target_end_date - 364 days. Create a mask for history rows where abs(date - analogue_date) <= 14 days. If the mask selects at least one row, forecast = mean of admissions for those rows. Else, find the single closest observation to analogue_date and use its value. If no observations exist at all (should not happen given non-empty history), forecast = median of all admissions. 7. Clip forecast to max(0, forecast). 8. Write {\"prediction\": forecast} to ./working/prediction.json. Fallback: if the +/-14-day window yields zero rows, fall back to the single closest observation; if history is entirely empty, forecast = 0. Deterministic, no learned parameters, runs in <1 second.", "rationale": "The parent uses the single closest observation to the analogue date for long-lag origins. In the long_lag case, the analogue date is 2023-11-18 (value 123). The 83-row history (2022-10-01 through 2024-04-27) contains weekly observations throughout November 2023, so adjacent weeks (e.g., 2023-11-11, 2023-11-25) are available and would provide a smoother estimate of the early-November seasonal level.", "title": "Windowed seasonal analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "gap_days = (2024-11-16 - 2024-04-27).days = 203, which is > 21, so the long-lag branch is taken; forecast equals the mean of all history observations with dates in [2023-11-04, 2023-12-02], a window that includes 2023-11-18 (value 123) and up to four adjacent weekly observations."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 572.1285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Smoothed persistence via recent-4 mean for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 21: use mean of last min(4, n) admissions values.
   Fallback: if n < 2, use the single available value (k=1 naturally handles this).
4. Else: compute seasonal analogue (target_end_date - 364 days), find closest
   observation within 28 days; if found, use its value; otherwise use median
   of all admissions.
5. Clip to nonnegative.

Rationale: Averaging the last 4 weekly observations reduces the impact of
week-to-week noise in influenza admissions, lowering MAE on the 28 short-lag
origins (14-day gap) where the last observation is the primary signal but
can be a transient spike.

No learned parameters; fully deterministic; runs in <1 second.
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

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap in days between last observation and target end date
    last_date = history["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Smoothed persistence: mean of last min(4, n) values
        n = len(history)
        k = min(4, n)
        forecast = float(history["admissions"].iloc[-k:].mean())
    else:
        # Seasonal analogue: find observation closest to (target_end_date - 364 days)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - analogue_date).abs()
        idx_A = date_diffs.idxmin()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=28):
            forecast = float(history["admissions"].iloc[idx_A])
        else:
            # No close analogue available; fall back to median of all admissions
            forecast = float(history["admissions"].median())

    # Clip to nonnegative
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
