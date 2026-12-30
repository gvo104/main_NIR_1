# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "The ratio between the 52-week analogue and the value 2 weeks before it captures the expected seasonal slope. Multiplying the most recent observation by this ratio yields a forecast that reflects both the current season's intensity and the anticipated seasonal progression. This should reduce MAE primarily on the 28 short-lag origins where a recent observation is available and the 52-week analogue's absolute level may not match the current season's scale.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv and filter to dates <= issue_date.\n2. Compute d0 = target_end_date - 364 days. Find the history row at d0 (exact match or nearest within 14 days). Call its value 'analogue'.\n3. Compute d1 = d0 - 14 days (i.e., target_end_date - 378 days). Find the history row at d1 (exact match or nearest within 14 days). Call its value 'pre_analogue'.\n4. Let 'recent' = the admissions value of the last row in the filtered history.\n5. If pre_analogue > 0 and both analogue and pre_analogue are found: ratio = analogue / pre_analogue; prediction = recent * ratio.\n6. Fallback: if pre_analogue is 0 or missing, or if analogue is missing, fall back to the parent's logic (use analogue if found, else closest within 14 days of d0, else mean of last 3 observations, else 0).\n7. Clamp prediction to max(0, prediction). Write to ./working/prediction.json.", "rationale": "In the short_lag case, the parent forecasts 534 (the 52-week analogue at 2023-11-25), but the most recent observation (2024-11-09) is only 182, suggesting the current season is tracking well below last year's level. The calendar rows show 2023-11-11 = 427, so the seasonal slope ratio is 534/427 ≈ 1.25. Applying this to the recent value gives 182 × 1.25 ≈ 228, which accounts for the current season being roughly 43% as intense as last year at the comparable point in the curve.", "title": "Seasonal Ratio Scaling", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "forecast = 182 * (534 / 427) ≈ 227.6, using the last observation (182) scaled by the seasonal slope ratio derived from calendar rows (534 at 2023-11-25 divided by 427 at 2023-11-11)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 470.77142857142854. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
52-Week Calendar Analogue for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is annual seasonality. Compute d0 = target_end_date - 364 days.
If a history row exists at exactly d0, use its admissions value as the forecast.
Otherwise, use the closest row within 14 days of d0.
Fallback: mean of last 3 observations if no row is within 14 days of d0.
Final fallback: 0 if history is empty.

Applicability: Best when the history contains data from the same calendar period
in the previous year (e.g., prior autumn for a current autumn target).
No training required; pure calendar-date lookup.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        # Look for exact date match
        exact = df[df["date"] == d0]
        if len(exact) > 0:
            prediction = float(exact.iloc[0]["admissions"])
        else:
            # Find closest row within 14 days of d0
            date_diff = (df["date"] - d0).dt.days.abs()
            mask = date_diff <= 14
            if mask.any():
                min_diff = date_diff[mask].min()
                closest = df.loc[date_diff[mask] == min_diff]
                prediction = float(closest.iloc[0]["admissions"])
            else:
                # Fallback: mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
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
