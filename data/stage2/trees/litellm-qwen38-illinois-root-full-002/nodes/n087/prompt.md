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

sample_id: n087. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d001", "hypothesis": "Averaging all observations within ±14 days of the 52-week analogue date (instead of using only the single closest point) reduces the variance of the seasonal level estimate, improving MAE on the 7 long-lag origins.", "implementation_instructions": "1. Load history.csv and task.json as in the parent. 2. Compute gap_days. 3. If gap_days <= 21: keep parent logic (persistence). 4. If gap_days > 21: compute analogue_date = target_end_date - 364 days. Select all rows where |row_date - analogue_date| <= 14 days. If at least one row is selected, prediction = mean of their admissions. If no rows fall in the window, fall back to the single nearest observation (parent behavior). If still none, fall back to persistence. 5. Clip to max(0, prediction); if non-finite set to 0. Fallback chain: window mean → nearest point → persistence → 0.", "rationale": "In the long_lag case the analogue date is 2023-11-18 with 72 admissions. The history is weekly with a maximum 7-day gap, so observations on 2023-11-11 and 2023-11-25 are present in the 83-row history. A single point is a noisy estimate of the seasonal level; a 3-point window average is more robust.", "title": "Analogue window average for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "prediction equals the mean of all history rows within ±14 days of 2023-11-18; with weekly data this includes at least 2023-11-11, 2023-11-18 (72), and 2023-11-25, yielding a value near 72"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 265.0857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Pure persistence for short-lag origins, raw 52-week analogue for long-lag origins.

Mechanism:
  1. Load history.csv and task.json. Parse dates, sort by date.
  2. Compute gap_days = (target_end_date - last_observation_date).days.
  3. If gap_days <= 21: prediction = last observation (pure persistence).
  4. If gap_days > 21:
     a. analogue_date = target_end_date - 364 days.
     b. Find the observation in the series closest to analogue_date.
     c. If within ±7 days: prediction = that observation's value (raw analogue).
     d. Otherwise: prediction = last observation (persistence fallback).
  5. Clip to max(0, prediction); if non-finite, set to 0.

Rationale:
  The persistence baseline (MAE 275.23) outperformed the parent blend (MAE 298.02).
  The parent's 15% seasonal weight on short-lag origins adds noise, and its multiplicative
  ratio on long-lag origins inflates forecasts by comparing spring peak levels to November
  levels. This implementation removes both sources of error: pure persistence for the 28
  short-lag origins, and the raw 52-week analogue (no ratio adjustment) for the 7 long-lag
  origins.

Fallbacks:
  - Empty series → 0.
  - No analogue within ±7 days → persistence.
  - Non-finite → 0.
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

    # Load and prepare history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    if len(series) == 0:
        prediction = 0.0
    else:
        # Compute gap between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            # Short-lag: pure persistence
            prediction = float(series.iloc[-1])
        else:
            # Long-lag: raw 52-week analogue
            analogue_date = target_end_date - pd.Timedelta(days=364)
            idx = series.index.get_indexer([analogue_date], method="nearest")[0]
            if idx >= 0 and abs((series.index[idx] - analogue_date).days) <= 7:
                prediction = float(series.iloc[idx])
            else:
                # Fallback to persistence if no close analogue
                prediction = float(series.iloc[-1])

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
