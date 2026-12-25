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

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "Blending the recent level with the seasonal analogue at the target date hedges between 'the current epidemic level persists' and 'last year's pattern repeats.' For short lags a 50/50 blend is balanced; for long lags (>60 days) where the recent level is from a different season, a 70/30 weight toward the seasonal analogue is more appropriate. This reduces variance from either single signal.", "implementation_instructions": "Read history.csv and task.json as before. Compute gap_days. Find seasonal_analogue_target = admissions at the date closest to (target_end_date - 364 days); if no observation within 21 days of that date, set to None. If gap_days <= 21: last_obs = last value; if seasonal_analogue_target is not None, forecast = 0.5 * last_obs + 0.5 * seasonal_analogue_target; else forecast = last_obs. If 22 <= gap_days <= 60: recent_mean = mean of last 3; if seasonal_analogue_target is not None, forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target; else forecast = recent_mean. If gap_days > 60: recent_mean = mean of last 3; if seasonal_analogue_target is not None, forecast = 0.7 * seasonal_analogue_target + 0.3 * recent_mean; else forecast = recent_mean. Clip to nonnegative. Fallback: if seasonal_analogue_target is None at any branch, use the parent's original logic for that branch.", "rationale": "The long_lag case shows last obs = 163 (2024-04-27, spring) while the seasonal analogue at target is 123 (2023-11-18, autumn). The parent uses only 123, ignoring that this year's spring peak (411) was much higher than last year's spring (37 on 2023-04-29), suggesting this year's flu season may be stronger overall. A blend captures both signals.", "title": "Weighted Seasonal Blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-13"], "expected": "Forecast should be 0.7*123 + 0.3*mean(366,217,163) ≈ 86.1 + 74.6 ≈ 161, higher than the parent's 123, reflecting a blend of seasonal and recent-level signals."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Recent Level (last observed value) forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Short lag (gap <= 21 days): forecast = last observed admissions.
- Medium lag (22-60 days): forecast = mean of last 3 observations.
- Long lag (> 60 days): forecast = annual analogue (observation closest to target_end_date - 364 days).
- All forecasts clipped to nonnegative.

Applicability: Three-branch structure covers all gap regimes from 14 to 203+ days.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        forecast = float(df["admissions"].iloc[-1])
    elif gap_days <= 60:
        n = min(3, len(df))
        forecast = float(df["admissions"].iloc[-n:].mean())
    else:
        # Annual analogue: target_end_date - 364 days (52 weeks)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        forecast = float(df["admissions"].iloc[idx])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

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
