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

sample_id: n013. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "Averaging admissions over a +/-14-day window around the 1-year analogue date (and blending with a 2-year analogue if available) reduces week-to-week noise in the seasonal reference. This should lower variance in the seasonal estimate compared to the parent's single-point analogue, particularly when the exact analogue date has an atypical value.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date.\n2. analogue_date_1 = target_end_date - 364 days. Find all rows with |date - analogue_date_1| <= 14 days; local_1 = mean of their admissions. If no rows found, local_1 = NaN.\n3. analogue_date_2 = target_end_date - 728 days. Find all rows with |date - analogue_date_2| <= 14 days; local_2 = mean of their admissions. If no rows found, local_2 = NaN.\n4. If both local_1 and local_2 are valid: seasonal_ref = 0.6*local_1 + 0.4*local_2.\n   If only local_1 valid: seasonal_ref = local_1.\n   If only local_2 valid: seasonal_ref = local_2.\n   If neither valid: seasonal_ref = median of all admissions.\n5. Compute level_ratio: recent_mean = mean of last 4 admissions; ref_date = last_obs_date - 364 days; baseline_mean = mean of up to 4 rows closest to ref_date. If baseline_mean > 0: damped = 0.5 + 0.5*(recent_mean/baseline_mean). Else damped = 1.0.\n6. prediction = seasonal_ref * damped.\n7. Fallback: if prediction not finite or < 0, use median of all admissions.\n8. Fallback: if len(df) < 10, prediction = median.\n9. Write {'prediction': prediction} to ./working/prediction.json.", "rationale": "The parent uses a single point estimate at target_end_date - 364 days. In the long_lag fixed input, calendar rows show 2023-11-18=652 and 2023-11-11=462, a 40% swing between adjacent weeks. Averaging over a local window smooths this noise and provides a more stable seasonal baseline.", "title": "Multi-reference seasonal local-mean ensemble", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-20"], "expected": "Analogue date = 2023-11-18 (value 652 in calendar_rows). Local window +/-14d includes 2023-11-11 (462) and 2023-11-18 (652), so local_1 is their mean (~557). Prediction should exceed 266 (last obs, a spring value) because the seasonal reference reflects November-level admissions"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
