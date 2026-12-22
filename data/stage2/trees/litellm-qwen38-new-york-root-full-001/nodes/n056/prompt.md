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

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d000", "hypothesis": "The damped trend captures recent momentum but discards the seasonal trajectory. Blending with a seasonal ratio (current_level / last_year_same_time * last_year_target_time) adds a second signal that reflects the expected seasonal shape over the 2-week horizon. This should reduce error when the 2-point trend is noisy or when the seasonal pattern is strong (rising or falling phase).", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv sorted by date.\n2. Compute gap = (target_end_date - last_date).days.\n3. If gap <= 28 (short-lag branch):\n   a. Damped trend: if len>=2, trend = last + 0.5*(last - prev); else trend = last.\n   b. Seasonal ratio: find ly_last = observation closest to (last_date - 364 days); find ly_target = observation closest to (target_end_date - 364 days).\n   c. If ly_last > 0 and ly_target found: seasonal = (last / ly_last) * ly_target.\n   d. Fallback: if ly_last <= 0 or ly_target not found, seasonal = trend.\n   e. prediction = 0.6 * trend + 0.4 * seasonal.\n4. If gap > 28 (long-lag branch): keep parent logic (3-week window around target_end_date - 364).\n5. Clamp to max(0, prediction). Write to ./working/prediction.json.", "rationale": "In the short_lag case, the last 6 values (7,0,5,7,15,55) show a clear seasonal rise. The calendar rows show last year at the same time was 88 (2023-11-11) and at the target time was 178 (2023-11-25). The current damped trend (75) ignores that last year the season was still rising steeply from 88 to 178 over that same 2-week window, suggesting the 2024 target may be higher than the trend alone implies.", "title": "Seasonal-ratio blend for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Short-lag branch taken (gap=14). Damped trend = 55+0.5*(55-15) = 75. ly_last = 88 (2023-11-11), ly_target = 178 (2023-11-25). Seasonal = (55/88)*178 = 111.25. Prediction = 0.6*75 + 0.4*111.25 = 89.5, which is greater than the parent's 75."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 298.57142857142856. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped trend for short-lag, seasonal 3-week window average for long-lag
forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days
    (short-lag branch):
      a. If at least 2 observations exist:
         prediction = last_val + 0.5 * (last_val - prev_val)
         where prev_val is the second-to-last admissions value.
      b. If only 1 observation exists:
         prediction = last_val (persistence fallback).
  - If the gap > 28 days (long-lag branch):
      a. Compute anchor = target_end_date - 364 days.
      b. Find the observation in history whose date is closest to anchor - 7 days.
      c. Find the observation in history whose date is closest to anchor.
      d. Find the observation in history whose date is closest to anchor + 7 days.
      e. prediction = mean of the 3 collected values.
      f. Fallback if no observations found: prediction = last_val.
  - Clamp prediction to max(0, prediction).

Rationale:
  In short-lag origins (14-day gap), the flu season is often in a dynamic phase
  (rising onset or falling recovery). Pure persistence ignores recent momentum.
  A damped trend prediction = last_val + 0.5*(last_val - prev_val) captures half
  the recent weekly change, reducing error when the season is trending consistently,
  while the 0.5 damping limits over-extrapolation at peaks or troughs.

  In long-lag origins, the seasonal 3-week window average around the same time
  last year provides the dominant signal.

Control check (sample n012):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - last_val = 55, prev_val = 15
  - prediction = 55 + 0.5 * (55 - 15) = 55 + 20 = 75.0
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: damped trend
        if len(df) >= 2:
            prev_val = float(df["admissions"].iloc[-2])
            prediction = last_val + 0.5 * (last_val - prev_val)
        else:
            prediction = last_val
    else:
        # Long-lag branch: 3-week window average around seasonal anchor
        anchor = target_end_date - pd.Timedelta(days=364)

        target_dates = [
            anchor - pd.Timedelta(days=7),
            anchor,
            anchor + pd.Timedelta(days=7),
        ]

        values = []
        for td in target_dates:
            diffs = (df["date"] - td).abs()
            idx = diffs.idxmin()
            values.append(float(df["admissions"].iloc[idx]))

        if len(values) > 0:
            prediction = sum(values) / len(values)
        else:
            prediction = last_val

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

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
