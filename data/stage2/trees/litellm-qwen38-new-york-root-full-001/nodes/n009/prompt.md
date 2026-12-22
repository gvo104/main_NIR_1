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

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "The flu season repeats in shape but varies in peak intensity year-over-year. Scaling last year's target-week value by the ratio of this year's latest observation to last year's same-week value captures both seasonal timing and interannual intensity change. For short-lag origins where the current season is ramping, this avoids both the overshoot of linear trend and the under/over-shoot of pure seasonal naive. Expected to improve MAE when the current season's intensity differs from last year's.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort by date. 2. If history is empty, write prediction 0. 3. Compute last_date = last row's date; weeks_ahead = (target_end_date - last_date).days / 7. 4. If weeks_ahead > 4 (long-lag): find row closest to target_end_date - 364 days; prediction = that row's admissions. 5. If weeks_ahead <= 4 (short-lag): a) S_target = admissions of row closest to target_end_date - 364 days. b) S_recent = admissions of row closest to last_date - 364 days. c) If S_recent > 0: prediction = S_target * (last_admissions / S_recent). d) Else: prediction = S_target. 6. Clamp prediction to >= 0. 7. Write {\"prediction\": prediction} to ./working/prediction.json. Fallbacks: empty history gives 0; S_recent == 0 or missing gives pure seasonal naive (S_target).", "rationale": "In the short_lag fixed input, recent admissions (55 on 2024-11-09) track below last year's same week (88 on 2023-11-11), indicating a weaker-than-last-year season. Pure seasonal naive would predict 178 (last year's 2023-11-25 value), likely overshooting. The ratio approach yields 178*(55/88)=111.25, adjusting for the observed ~37% lower intensity. The parent's linear trend on the last 6 weeks (7,0,5,7,15,55) would extrapolate a steep slope and likely overshoot further.", "title": "Seasonal ratio (year-over-year intensity scaling)", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "prediction equals 178 * (55/88) = 111.25, computed from S_target=178 (2023-11-25), S_recent=88 (2023-11-11), and last_obs=55 (2024-11-09), all present in the fixed input's calendar_rows and recent_rows."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 392.84272108843527. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Linear trend on last 6 weeks, clamped at zero.

Mechanism: Fit OLS (y = a + b*x, x=0..k-1) to the last min(6, n) observations.
Extrapolate to target_end_date via weeks_ahead = (target_end_date - last_date).days / 7.
prediction = a + b * (k - 1 + weeks_ahead), clamped to >= 0.

Fallback: If weeks_ahead > 4, use seasonal naive — the observation closest to
target_end_date minus 364 days (same weekday last year); if no history exists, use 0.

Applicability: Most useful in short-lag settings where recent observations show
a consistent directional trend (e.g., flu season onset) and the extrapolation
horizon is small. In long-lag settings the linear extrapolation is unreliable,
hence the seasonal naive fallback.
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

    n = len(df)
    last_date = df["date"].iloc[-1]
    weeks_ahead = (target_end_date - last_date).days / 7.0

    if weeks_ahead > 4:
        # Seasonal naive fallback: closest observation to same week last year
        if n > 0:
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])
        else:
            prediction = 0.0
    else:
        # Linear trend on last min(6, n) rows
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        if k >= 2:
            # OLS: np.polyfit returns [slope, intercept] for degree 1
            b, a = np.polyfit(x, y, 1)
            prediction = a + b * (k - 1 + weeks_ahead)
        else:
            # Single observation: use it directly
            prediction = y[0]

    # Clamp to nonnegative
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
