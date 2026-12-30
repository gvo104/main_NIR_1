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

sample_id: n012. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d000", "hypothesis": "The persistence baseline (MAE 407.74) outperforms the ratio-scaled annual analogue (MAE 529.01) by 121 points, indicating recent level is a dominant signal especially in short-lag. Blending persistence with the annual analogue, weighted toward persistence for short-lag and toward the analogue for long-lag, should reduce overall MAE by leveraging each signal where it is strongest.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date.\n2. Compute last_obs_date = df['date'].iloc[-1]; lag_days = (target_end_date - last_obs_date).days.\n3. persistence = float(df['admissions'].iloc[-1]).\n4. analogue_date = target_end_date - pd.Timedelta(days=364). Find the row in df with date closest to analogue_date; analogue = its admissions value.\n5. If lag_days <= 28: prediction = 0.7 * persistence + 0.3 * analogue.\n   If lag_days > 28: prediction = 0.3 * persistence + 0.7 * analogue.\n6. Fallback: if no row within 21 days of analogue_date exists, set prediction = persistence.\n7. Fallback: if len(df) < 2, prediction = 0.0.\n8. Clip: prediction = max(0.0, prediction). Ensure finite.\n9. Write {'prediction': prediction} to ./working/prediction.json.", "rationale": "Ancestor n000 (persistence) achieves MAE 407.74 while parent n005 achieves 529.01. The 28 short-lag origins (14-day lag) likely drive the gap: when the last observation is only 2 weeks before the target, the last value is a strong predictor, and the annual analogue introduces noise from year-to-year variation.", "title": "Lag-adaptive persistence-analogue blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2024-11-02"], "expected": "lag_days=14 so branch is short-lag: prediction = 0.7*347 + 0.3*701 = 453.2, which is closer to persistence (347) than to the raw analogue (701)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 529.0077587981308. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped ratio-scaled annual analogue for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the annual analogue: find the admissions value at the calendar position
   one year before target_end_date (target_end_date - 364 days, preserving day-of-week).
2. Scale the analogue by a damped ratio of this year's recent level to last year's
   same-period level. The damped ratio = 0.5 + 0.5 * (recent_mean / baseline_mean),
   which prevents extreme scaling while still capturing year-to-year intensity shifts.

Applicability: Works in both short-lag and long-lag regimes. In long-lag where
recent data is stale, the seasonal position from last year is the dominant signal,
and the ratio adjustment captures whether the current season is running stronger
or weaker than the prior year.

Fallbacks:
- If history has fewer than 53 rows, use the median of all observations.
- If baseline_mean == 0 (no meaningful prior-year baseline), use raw analogue.
- If prediction is not finite or negative, use median.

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

    if n_rows < 53:
        # Fallback: insufficient history, use median
        prediction = float(df["admissions"].median())
    else:
        # Step 3: Compute analogue date: target_end_date - 364 days (52 weeks)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row in history with date closest to analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = int(date_diffs.idxmin())
        analogue_value = float(df.loc[min_diff_idx, "admissions"])

        # Step 4: Compute recent_mean = mean of the last 4 admissions values
        n_recent = min(4, n_rows)
        recent_mean = float(df["admissions"].iloc[-n_recent:].mean())

        # Step 5: Compute ref_date = last observation date - 364 days
        ref_date = df["date"].iloc[-1] - pd.Timedelta(days=364)

        # Find the 4 rows in history with dates closest to ref_date
        ref_date_diffs = (df["date"] - ref_date).abs()
        n_baseline = min(4, n_rows)
        baseline_indices = ref_date_diffs.nsmallest(n_baseline).index
        baseline_mean = float(df.loc[baseline_indices, "admissions"].mean())

        # Step 6: Compute damped ratio and scaled prediction
        if baseline_mean > 0:
            ratio = recent_mean / baseline_mean
            damped_ratio = 0.5 + 0.5 * ratio
            prediction = max(0.0, analogue_value * damped_ratio)
        else:
            # Step 7: Fallback to raw analogue when baseline is zero
            prediction = analogue_value

    # Step 8: Safety check
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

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
