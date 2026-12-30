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

sample_id: n069. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d001", "hypothesis": "For the 7 long-lag origins (161-203 day gap), averaging the 2-3 observations within ±14 days of the annual analogue date reduces variance from single-week anomalies, and the 50/50 weight (validated in n006 at 405.94 vs n033 at 410.15) better balances the irrelevant spring last-value with the fall seasonal signal. Expected effect: 2-5 MAE point improvement on the 7 long-lag origins.", "implementation_instructions": "Read task.json and history.csv. Compute gap = (target_end_date - last_date).days. If gap <= 60 (short-lag): prediction = last_value (unchanged from parent). If gap > 60 (long-lag): (1) Compute analogue_target = target_end_date - 364 days. (2) Select all rows in df where |date - analogue_target| <= 14 days. (3) If at least one row is found: analogue_value = mean of their admissions. If none found: analogue_value = median of all admissions in df (fallback). (4) prediction = 0.5 * last_value + 0.5 * analogue_value. (5) Clamp to >= 0. Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback: if df is empty, output 0.0. If no rows within 14 days of analogue_target, use median of all admissions as analogue_value.", "rationale": "n006 (50/50 blend) scored 405.94 while n033 (30/70 blend, the parent) scored 410.15, a 4.2 MAE difference attributable entirely to the long-lag weight change since both use pure persistence for short-lag. A single-point analogue is also noisy; the calendar_rows for long_lag show 2023-11-18=652, and adjacent weeks (2023-11-11, 2023-11-25) are within the 83-row history range (2022-10-01 to 2024-04-27), making multi-week averaging feasible.", "title": "Multi-week seasonal analogue with 50/50 blend for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Analogue target is 2023-11-18; calendar_rows confirms 2023-11-18=652 is in history. Branch: multi-week window finds at least this row (and likely 2023-11-11, 2023-11-25 within ±14 days). Prediction = 0.5*266 + 0.5*(mean of found values) ≈ 0.5*266 + 0.5*~650 ≈ 458"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 410.1485714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Analogue-dominant long-lag blend (30/70) for weekly Florida influenza hospital admissions.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 60 (short lag): prediction = last_value (pure persistence)
- If gap > 60 (long lag):
  - Find annual analogue: the observation whose date is closest to (target_end_date - 364 days)
  - If no observation within 14 days of the analogue date, use median of all admissions
  - prediction = 0.3 * last_value + 0.7 * analogue_value
- Clamp to >= 0.

Rationale: For long-lag origins (gap > 60 days), the last observation is from a
different flu season (e.g., spring) while the target is in fall. The annual analogue
(same week last year) is more relevant than the current spring level. Weighting the
analogue at 70% and the last value at 30% reduces contamination from the irrelevant
spring level while retaining some information from the current year's observed magnitude.

Deviation from parent: The parent used two-week smoothed persistence for short-lag
and a 50/50 blend for long-lag. This direction uses pure persistence for short-lag
and a 30/70 blend (favouring the analogue) for long-lag.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if no history rows, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: pure persistence
        prediction = last_value
    else:
        # Long lag: blend last value with annual analogue (30/70)
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to the analogue target
        date_diffs = (df["date"] - analogue_target).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days

        if min_diff_days <= 14:
            analogue_value = float(df.iloc[idx]["admissions"])
        else:
            # Fallback for analogue: median of all observations
            analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.3 * last_value + 0.7 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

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
