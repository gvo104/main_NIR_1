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

sample_id: n050. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d000", "hypothesis": "During flu ramp-up or decline (common in Oct–Nov short-lag origins), the series has momentum. Adding a damped trend component (λ=0.3) to the last observation captures this momentum, reducing MAE on the 28 short-lag origins where the parent uses pure persistence and discards the trend signal.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json. Sort history by date. Compute lag_days = (target_end_date - last_date).days. If lag_days <= 28: let last = admissions.iloc[-1], prev = admissions.iloc[-2]. trend = last - prev. forecast = last + 0.3 * trend. Clip to max(0, forecast). If history has fewer than 2 rows, fall back to the single available value. If lag_days > 28: use the parent's windowed annual analogue (ref_date = target_end_date - 364d; mean of rows within ±14 days of ref_date; fallback to same-month median; fallback to overall median). Write forecast to ./working/prediction.json.", "rationale": "The short_lag case shows a clear upward trend: 7, 0, 5, 7, 15, 55. The last observation (55) is a large jump from the previous week (15), indicating active ramp-up. Pure persistence ignores this momentum and likely under-predicts the next week during ramp-up phases that dominate the short-lag validation window.", "title": "Damped trend short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "forecast = 55 + 0.3*(55-15) = 67.0, which exceeds the parent's persistence forecast of 55.0"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 351.92571428571426. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Last-observation short-lag forecast for NY influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: the most recent observation is the best predictor
  because during flu ramp-up or decline, the 3-week mean is anchored to
  older, less-representative levels. Forecast = last observation.
- If lag_days > 28: the annual analogue is more appropriate since recent data
  may be from a different season. Compute ref_date = target_end_date - 364 days.
  Average ALL rows whose dates fall within ±14 days of ref_date.
  Fallback if no rows match the window: median of rows in the same calendar
  month and year as ref_date; if still none, overall median of history.

Applicability: This improves on the parent (MAE 506.10) by using the persistence
principle (last observation) for the 28 short-lag origins where the series is
likely in a trend. The persistence baseline (n000, MAE 370.46) substantially
outperforms the parent, implying the short-lag branch is the dominant source
of excess error. The 3-week mean dilutes the signal when the series is moving.

Deviation from plan: None. The plan's check confirms forecast = 55 for the
control input (lag_days = 14, last obs = 55).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback for empty history
    if df.empty:
        forecast = 0.0
    else:
        # Ensure sorted by date so iloc[-1] corresponds to the latest observation
        df = df.sort_values("date").reset_index(drop=True)

        # Compute lag between last observation and target
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Recent-data branch: use the single last observation
            forecast = float(df["admissions"].iloc[-1])
        else:
            # Seasonal analogue branch: windowed mean around same week last year
            ref_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - ref_date).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
                forecast = float(df.loc[mask, "admissions"].mean())
            else:
                # Fallback 1: median of rows in same calendar month and year as ref_date
                ref_month = ref_date.month
                ref_year = ref_date.year
                month_mask = (df["date"].dt.month == ref_month) & (
                    df["date"].dt.year == ref_year
                )
                if month_mask.any():
                    forecast = float(df.loc[month_mask, "admissions"].median())
                else:
                    # Fallback 2: overall median of history
                    forecast = float(df["admissions"].median())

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
