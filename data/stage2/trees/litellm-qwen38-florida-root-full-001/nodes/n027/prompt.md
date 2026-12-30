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

sample_id: n027. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d001", "hypothesis": "For long-lag origins (161-203 days), the last observation is from spring (end of flu season) while the target is in peak flu season (Nov-Dec). The spring value is from a completely different season and acts as a downward bias on the prediction. Reducing its weight from 0.3 to 0.1 lets the seasonal analogue dominate, which is the only signal from the correct season. Expected to reduce MAE on the 7 long-lag origins.", "implementation_instructions": "1. Read task.json and history.csv as in the parent.\n2. Compute lag_days, persistence, and analogue exactly as in the parent (single closest point within 21 days of target_end_date - 364).\n3. Blend weights: if lag_days <= 28: 0.7*persistence + 0.3*analogue (unchanged). If lag_days > 28: 0.1*persistence + 0.9*analogue (changed from 0.3/0.7).\n4. Fallback: if no analogue within 21 days, use persistence alone (same as parent).\n5. Clip to 0.0, check finiteness. Write prediction.json.", "rationale": "In the long_lag case, persistence = 266 (2024-04-27, spring tail) while the analogue = 652 (2023-11-18, peak flu). The parent's 0.3 weight on the spring value pulls the prediction down to 536.2, underestimating what is likely a peak-season target. The spring value carries almost no information about November flu intensity.", "title": "Reduced persistence weight for long lag (0.1/0.9)", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "lag_days=203>28 so long-lag branch: prediction = 0.1*266 + 0.9*652 = 613.4 (vs parent's 536.2 with 0.3/0.7 weights)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 353.51428571428573. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive persistence-analogue blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the lag: lag_days = (target_end_date - last_obs_date).days
2. Compute persistence: the last observed admissions value.
3. Compute the annual analogue: the admissions value at the calendar position
   one year (364 days) before target_end_date, preserving day-of-week.
4. Blend based on lag:
   - Short lag (<= 28 days): 0.7 * persistence + 0.3 * analogue
   - Long lag (> 28 days): 0.3 * persistence + 0.7 * analogue

Applicability: In short-lag regimes (14-day lag), the last observation is a strong
predictor of the next week's value, and the annual analogue introduces noise from
year-to-year variation. In long-lag regimes (up to 203 days), the last observation
is stale and the seasonal position from last year becomes the dominant signal.

Fallbacks:
- If no row within 21 days of analogue_date exists, use persistence.
- If len(df) < 2, use 0.0.
- If prediction is not finite or negative, clip to 0.0.

No material deviation from the assigned direction.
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

    # Fallback: insufficient history
    if n_rows < 2:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 2: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 3: Persistence
    persistence = float(df["admissions"].iloc[-1])

    # Step 4: Annual analogue (target_end_date - 364 days, preserving day-of-week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Find the row in history with date closest to analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    min_diff_idx = int(date_diffs.idxmin())
    min_diff_days = date_diffs.iloc[min_diff_idx].days
    analogue_value = float(df.loc[min_diff_idx, "admissions"])

    # Fallback: if no row within 21 days of analogue_date, use persistence
    if min_diff_days > 21:
        prediction = persistence
    else:
        # Step 5: Blend based on lag
        if lag_days <= 28:
            prediction = 0.7 * persistence + 0.3 * analogue_value
        else:
            prediction = 0.3 * persistence + 0.7 * analogue_value

    # Step 8: Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, persistence)

    # Step 9: Write output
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
