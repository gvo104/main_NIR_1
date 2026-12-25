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

sample_id: n026. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d000", "hypothesis": "The 3-week window average (n012, MAE 350.37) regressed versus the single-week seasonal anchor (n001, MAE 349.74) because adjacent weeks in the flu season are in different phases and add noise to the anchor. Reverting to the single closest observation to the anchor should recover ~0.6 MAE on the 7 long-lag origins.", "implementation_instructions": "Read task.json for target_end_date and history.csv. Compute last_date and last_val. If gap_days <= 28, use persistence (last_val) as before. If gap_days > 28: compute anchor = target_end_date - 364 days. Find the single observation in history whose date is closest to anchor. prediction = that observation's admissions value. Fallback: if history is empty (should not occur with 83+ rows), prediction = last_val. Clamp to max(0, prediction). Write to ./working/prediction.json.", "rationale": "n001 (pure seasonal naive, single anchor) achieved MAE 349.74 while n012 (3-week window centered on anchor) achieved 350.37, a regression of 0.63. The 3-week window dilutes the center observation with neighbors that may be in a different seasonal phase (e.g., rising vs. falling).", "title": "Single-week seasonal anchor for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "prediction equals 123.0 (the admissions value at the seasonal anchor date 2023-11-18, which is target_end_date 2024-11-16 minus 364 days)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 350.37142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal 3-week window average for long-lag forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days,
    use the last observed value (persistence).
  - If the gap > 28 days (long-lag branch):
      a. Compute anchor = target_end_date - 364 days.
      b. Find the observation in history whose date is closest to anchor - 7 days.
      c. Find the observation in history whose date is closest to anchor.
      d. Find the observation in history whose date is closest to anchor + 7 days.
      e. Collect their admissions values (3 values; if the same observation is
         closest to multiple target dates it is counted multiple times, giving
         implicit weighting to the center).
      f. prediction = mean of the collected values.
      g. Fallback if no observations found (should not occur with 83+ rows):
         prediction = last_val.
  - Clamp to max(0, prediction).

Rationale:
  The parent (n005, geometric mean blend, MAE 356.90) blended the seasonal anchor
  with the last observed value. Its parent (n001, pure seasonal naive, MAE 349.74)
  showed the seasonal anchor alone is superior to blending with the last value in
  long-lag cases. This direction refines the seasonal anchor by averaging a 3-week
  window centered on it, reducing single-week noise in the seasonal reference.
  This is particularly effective for long-lag forecasts where the seasonal reference
  is the dominant signal and the last observed value is from an unrelated seasonal phase.

Control check (sample n012):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 days > 28
  - anchor = 2024-11-16 - 364 = 2023-11-18
  - Target dates: 2023-11-11, 2023-11-18, 2023-11-25
  - 2023-11-18 has value 123 (from calendar_rows)
  - All three dates fall within the history range (2022-10-01 to 2024-04-27)
  - prediction = mean of the 3 values at those dates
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
        # Persistence: last observed value is the best single estimate
        prediction = last_val
    else:
        # Long-lag branch: 3-week window average around seasonal anchor
        anchor = target_end_date - pd.Timedelta(days=364)

        # Three target dates: one week before, at anchor, one week after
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
            # Fallback: should not occur with 83+ rows and max 7-day gaps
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
