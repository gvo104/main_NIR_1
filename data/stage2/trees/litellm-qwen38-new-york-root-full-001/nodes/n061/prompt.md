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

sample_id: n061. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d001", "hypothesis": "Scaling the last observation by the year-over-year seasonal ratio (target's same-week-last-year value divided by last-obs's same-week-last-year value) captures the seasonal growth or decline pattern, yielding a better 2-week-ahead forecast than raw persistence when the flu season is in a rapid growth or decay phase. Expected effect: improved accuracy on short-lag origins where the season is accelerating or decelerating, while remaining close to persistence when the seasonal ratio is near 1.", "implementation_instructions": "Read task.json and history.csv. Sort by date. Compute gap_days. If gap_days <= 28: (1) last_date, last_val = last row. (2) last_ly_date = last_date - 364 days; find closest row, call its value last_ly_val. (3) target_ly_date = target_end_date - 364 days; find closest row, call its value target_ly_val. (4) If last_ly_val > 0: ratio = target_ly_val / last_ly_val; prediction = last_val * ratio. (5) Fallback if last_ly_val == 0 or not found: prediction = last_val (pure persistence). If gap_days > 28: same as parent (same-week-last-year anchor). Fallback for empty history: prediction = 0.0. Clamp to nonnegative. Write prediction.json.", "rationale": "In the short_lag case, last year the same period went from 88 (2023-11-11) to 178 (2023-11-25), a ratio of ~2.0, indicating rapid seasonal onset. The current value of 55 (2024-11-09) sits in a similar early-onset phase, so a ratio-adjusted prediction (~111) better reflects the expected trajectory than either 55 (persistence) or 35 (two-week mean).", "title": "Seasonal-ratio adjusted persistence for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "prediction equals 55 * (178/88) ≈ 111.25, using last_val=55, last_ly_val=88 (2023-11-11), target_ly_val=178 (2023-11-25)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 429.42857142857144. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Same-week-last-year anchor for long-lag, two-week mean for short-lag.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days:
      a. If len(df) >= 2: prediction = mean of the last two admissions values.
      b. If len(df) == 1: prediction = the single value (fallback).
  - If the gap > 28 days (long-lag branch):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. prediction = seasonal_val.
      d. Fallback: if history is empty, prediction = 0.0; if no seasonal row can be found
         but a last row exists, use the last admissions.
  - Clamp to nonnegative and write prediction.json.

Rationale:
  The parent's geometric blend (sqrt(seasonal_val * last_val)) for long-lag cases
  can pull the forecast toward a stale current value that represents a different
  seasonal phase. Using the same-week-last-year value directly as the sole level
  signal should reduce long-lag error, particularly when the stale current value
  is far from the target season.

Control check (sample n029):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 days > 28
  - target_last_year = 2024-11-16 - 364 days = 2023-11-18
  - Row at 2023-11-18 has admissions = 123
  - prediction = 123.0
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

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-lag branch: mean of last two observations
            if len(df) >= 2:
                prev_val = float(df["admissions"].iloc[-2])
                prediction = (last_val + prev_val) / 2.0
            else:
                # Fallback: only one observation available
                prediction = last_val
        else:
            # Long-lag branch: same-week-last-year anchor
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])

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
