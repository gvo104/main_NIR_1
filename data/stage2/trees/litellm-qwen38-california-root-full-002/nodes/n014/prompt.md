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

sample_id: n014. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d000", "hypothesis": "The flu season's week-to-week progression follows a similar multiplicative shape each year. Scaling the current level by the ratio of last year's target-week to last year's current-week captures seasonal acceleration that the fixed-beta trend misses. Expected to significantly reduce MAE on the 28 short-lag origins where the season is building rapidly in Nov-Dec.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days <= 28 (short-lag): a) Compute last_year_target = target_end_date - 364 days; last_year_current = last_date - 364 days. b) Find the history row closest to last_year_target (within 21 days) → ly_target_val. c) Find the history row closest to last_year_current (within 21 days) → ly_current_val. d) If both found and ly_current_val > 0: ratio = ly_target_val / ly_current_val; seasonal_fc = last_admissions * ratio. e) trend_fc = last_admissions + 0.3*(last_admissions - prev_admissions) (parent's formula, fallback to last_admissions if <2 rows). f) forecast = 0.6 * seasonal_fc + 0.4 * trend_fc. g) If either last-year row not found within 21 days or ly_current_val == 0: forecast = trend_fc. 4. If gap_days > 28: use parent's long-lag annual analogue logic unchanged. 5. Clip to max(0, forecast); if not finite, use last_admissions. 6. Write to ./working/prediction.json.", "rationale": "In the short_lag case, last year's value at the target week (2023-11-25: 459) is nearly 2× the value at the current week (2023-11-11: 231), yet the parent's trend-adjusted forecast (157.9) only adds 10% above the last observation (142), ignoring the strong seasonal ramp-up evident in the calendar rows.", "title": "Seasonal ratio scaling for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "forecast > 200 (seasonal ratio 459/231≈1.99 scales 142 to ~282; 0.6-weighted blend with trend 157.9 gives ~232, well above parent's 157.9)"}}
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
