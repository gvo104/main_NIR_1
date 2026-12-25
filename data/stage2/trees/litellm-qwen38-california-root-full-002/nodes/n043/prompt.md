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

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d001", "hypothesis": "Averaging the last 2 weekly observations for short-gap origins (gap <= 28 days) reduces forecast variance by smoothing week-to-week noise in flu admissions. The 1-week lag cost of including the previous week is small relative to the typical week-to-week swing (~50 admissions observed in recent data), yielding a net MAE reduction of ~5-15 points on the 28 short-gap origins.", "implementation_instructions": "1. Read ./input/history.csv and ./input/task.json.\n2. Sort history by date. Let n = len(df), last_date = df['date'].iloc[-1].\n3. Compute gap_days = (target_end_date - last_date).days.\n4. If gap_days <= 28 and n >= 2: forecast = float(df['admissions'].iloc[-2:].mean()).\n5. Else (long-gap or n < 2): forecast = float(df['admissions'].iloc[-1]) (persistence fallback).\n6. Clip to nonnegative: forecast = max(0.0, forecast).\n7. Ensure finite: if not np.isfinite(forecast), set forecast = 0.0.\n8. Write {\"prediction\": forecast} to ./working/prediction.json.\n\nFallback: If n == 0, write {\"prediction\": 0.0}. If n == 1, use that single value as persistence.", "rationale": "The short_lag recent rows show values 89 (2024-11-02) and 142 (2024-11-09), a week-to-week swing of 53 admissions. Persistence uses only 142, which is sensitive to a single noisy week. The 2-week average (115.5) is more robust to single-week outliers while remaining close to the current level. Ancestor n003 showed that trend extrapolation overshoots, confirming that a level-based estimate (average) is safer than a slope-based one.", "title": "Two-Week Average for Short-Gap", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "Forecast equals (89 + 142) / 2 = 115.5, the mean of the two most recent observations."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 540.7. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Persistence for Short-Gap with Seasonal-Analogue Blend for Long-Gap
weekly California influenza hospital admissions forecasting.

Mechanism:
- Short-gap case (gap_days <= 28 and n >= 3): Use the last observation
  (persistence) as the forecast. This avoids over/under-shoot from trend
  extrapolation during the noisy rising phase of flu season.

- Long-gap case (gap_days > 28 or n < 3): Blend the annual-analogue
  observation (closest date to target_end_date - 364 days within 14 days)
  50/50 with the mean of all same-calendar-month observations across all
  available years in history. If no annual analogue is within 14 days,
  the analogue is set to the mean of the last 4 observations. If fewer
  than 2 same-month rows exist, the blend reduces to the analogue alone.

The forecast is clipped to be nonnegative and finite.

Deviation from parent (n009): The parent used a damped trend (phi=0.7)
for the short-gap case. This implementation replaces that with simple
persistence (last observation), which the planner direction hypothesizes
will reduce MAE on the 28 short-gap origins by eliminating trend
extrapolation error.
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
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Persistence: use the last observation as the forecast
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-gap: blend annual analogue with multi-year seasonal mean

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
            # Fewer than 2 same-month rows: seasonal_mean = analogue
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
