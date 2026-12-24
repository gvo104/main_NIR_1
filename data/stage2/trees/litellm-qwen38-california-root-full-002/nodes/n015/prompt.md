# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n015. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d001", "hypothesis": "A parametric model with sinusoidal seasonal features and a linear time trend fitted to all available history captures the annual flu cycle and overall level simultaneously, producing a more robust short-lag forecast than the parent's 2-point heuristic that discards the broader seasonal context. Expected to reduce MAE on short-lag origins by properly accounting for the target date's position in the seasonal cycle.", "implementation_instructions": "1. Read history.csv and task.json. 2. Compute gap_days. 3. If gap_days <= 28: a) For each row, compute iso_week = date.isocalendar().week and t = row_index (0-based). b) Build feature matrix X with columns: sin(2*pi*iso_week/52), cos(2*pi*iso_week/52), t. c) Fit OLS: admissions ~ X (using numpy.linalg.lstsq or sklearn LinearRegression). d) For target_end_date, compute its iso_week and t_target = len(df) (one step beyond last observation). e) Build x_target = [sin(2*pi*w/52), cos(2*pi*w/52), t_target]. f) forecast = x_target @ coefficients. g) Fallback: if len(df) < 10 or lstsq fails, use last_admissions. 4. If gap_days > 28: use parent's long-lag logic unchanged. 5. Clip to max(0, forecast); if not finite, use last_admissions. 6. Write to ./working/prediction.json.", "rationale": "The short_lag history spans 111 weeks covering ~2 full flu seasons with clear annual cycles (low in summer, high in winter). The parent uses only the last 2 observations (142, 89) and ignores the well-established seasonal peak that the calendar row 2023-11-25=459 confirms for this time of year.", "title": "Seasonal regression with sin/cos and linear trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26", "2023-11-25"], "expected": "forecast > 150 (seasonal model predicts peak-season value for late Nov well above current 142; parent gives 157.9)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 465.69714285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Trend-adjusted last observation for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): If at least 2 observations are available,
  forecast = last_admissions + 0.3 * (last_admissions - prev_admissions).
  This captures momentum from the most recent two weeks. If only 1
  observation exists, fall back to plain persistence (last_admissions).
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364
  days) as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Applicability: Works across all 35 rolling origins where the last observation
can be up to 203 days before the target date. The trend component (beta=0.3)
is designed to reduce MAE on the 28 short-lag origins where the season is
building and pure persistence underestimates the next week.

Control check: With last=142 (2024-11-09) and prev=89 (2024-11-02),
gap=14 days -> forecast = 142 + 0.3*(142-89) = 157.9.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: trend-adjusted last observation
        if len(df) >= 2:
            prev_admissions = float(df["admissions"].iloc[-2])
            forecast = last_admissions + 0.3 * (last_admissions - prev_admissions)
        else:
            forecast = last_admissions
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find closest row to analogue_date within 14 days
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            # Fallback: median of last 4 observations
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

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
