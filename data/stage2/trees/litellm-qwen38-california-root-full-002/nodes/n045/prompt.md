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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d001", "hypothesis": "For long-gap origins, collecting all observations within ±14 days of the target's seasonal position across every available prior year (target_end_date - 364*y for y=1,2,...) and averaging them yields a more precise and robust seasonal reference than the parent's 50/50 blend of a single annual analogue with a same-calendar-month mean. The same-month mean includes observations up to 2 weeks away in seasonal position, diluting the signal.", "implementation_instructions": "Read history.csv and task.json as in the parent. For the long-gap case (gap_days > 28 or n < 3): (1) Compute seasonal_target = target_end_date - 364 days. (2) For y = 1, 2, 3 (up to 3 prior years), define window_center_y = target_end_date - 364*y. Collect all observations whose date falls within ±14 days of window_center_y. (3) If the collected set has >= 2 observations, forecast = mean of their values. (4) If exactly 1 observation is collected, forecast = that value. (5) If 0 observations are collected, fall back to the parent's original long-gap logic (50/50 blend of annual analogue and same-month mean). For the short-gap case, preserve the parent's seasonal ratio scaling unchanged. Clip to nonnegative, ensure finite.", "rationale": "In the long_lag case, the parent uses 0.5*360 (single analogue at 2023-11-18) + 0.5*same_month_mean. The same-month (November) mean spans the entire month, mixing early-November and late-November values that can differ substantially during a rising or falling season. The 83-row history (2022-10-01 to 2024-04-27) contains November 2022 observations that the parent's same-month mean includes but at imprecise seasonal alignment.", "title": "Multi-year seasonal position mean for long-gap", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "2023-11-18 (value 360) is 2 days from 2023-11-16 (target_end_date - 364), so it is always included in the collected set. The 83-row history spans 2022-10-01 to 2024-04-27 and includes November 2022, so at least one additional observation near 2022-11-16 may be collected. Forecast equals the mean of all collected same-position observations and is finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 496.4974241471504. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for weekly California influenza hospital admissions.

Mechanism:
- Short-gap case (gap_days <= 28, n >= 3): Compute a year-over-year ratio
  that captures the seasonal trajectory at the current point in the season.
  Specifically:
    (1) A = observation closest to (target_end_date - 364 days) within 14 days
    (2) B = observation closest to (last_obs_date - 364 days) within 14 days
    (3) If both A and B are found and B > 0: forecast = last_obs * (A / B)
    (4) Fallback: persistence (last observation value) if either A or B is
        not found or B == 0.

  The ratio A/B encodes the seasonal shape: when the season is rising
  (A > B), the forecast scales up from the current level; when declining
  (A < B), it scales down. This directly captures acceleration or
  deceleration that a linear or damped trend would miss.

- Long-gap case (gap_days > 28 or n < 3): Use the parent's blend logic:
  50/50 blend of the annual-analogue observation (closest to target_end_date
  - 364 days within 14 days) with the mean of all same-calendar-month
  observations across all available years.

The forecast is clipped to be nonnegative and finite.

Deviation from parent: The parent used a damped OLS trend for the short-gap
case. This implementation replaces that with the seasonal ratio scaling as
specified by the direction. The long-gap fallback is preserved unchanged.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Seasonal ratio scaling
        # A: observation closest to (target_end_date - 364 days) within 14 days
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs_a = (df["date"] - target_minus_364).abs()
        idx_a = diffs_a.idxmin()
        min_diff_a = diffs_a.loc[idx_a]

        if min_diff_a <= pd.Timedelta(days=14):
            A = float(df["admissions"].iloc[idx_a])
        else:
            A = None

        # B: observation closest to (last_obs_date - 364 days) within 14 days
        last_obs_minus_364 = last_date - pd.Timedelta(days=364)
        diffs_b = (df["date"] - last_obs_minus_364).abs()
        idx_b = diffs_b.idxmin()
        min_diff_b = diffs_b.loc[idx_b]

        if min_diff_b <= pd.Timedelta(days=14):
            B = float(df["admissions"].iloc[idx_b])
        else:
            B = None

        if A is not None and B is not None and B > 0:
            forecast = last_obs * (A / B)
        else:
            # Fallback: persistence
            forecast = last_obs
    else:
        # Long-gap: blend annual analogue with multi-year seasonal mean (parent logic)

        # Step 1: Find annual analogue (closest to target_end_date - 364 days)
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            analogue = float(df["admissions"].iloc[idx])
        else:
            # No close annual analogue; use mean of last 4 observations
            k = min(4, n)
            analogue = float(df["admissions"].iloc[-k:].mean())

        # Step 2: Find same-calendar-month observations
        target_month = target_end_date.month
        same_month_mask = df["date"].dt.month == target_month
        same_month_rows = df[same_month_mask]

        # Step 3: Compute seasonal mean or fall back to analogue
        if len(same_month_rows) >= 2:
            seasonal_mean = float(same_month_rows["admissions"].mean())
        else:
            seasonal_mean = analogue

        # Step 4: Blend 50/50
        forecast = 0.5 * analogue + 0.5 * seasonal_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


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
