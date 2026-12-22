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

sample_id: n013. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "Using the mean of the last two observations instead of the last value alone reduces the impact of single-week spikes or dips in the short-lag branch, which accounts for 28 of 35 validation origins and thus dominates the overall MAE.", "implementation_instructions": "Read task.json for target_end_date and history.csv. Compute gap = (target_end_date - last_date).days. If gap <= 28 and len(df) >= 2: prediction = mean of the last two admissions values. If gap <= 28 and len(df) == 1: prediction = the single value (fallback). If gap > 28: use the parent's geometric-mean seasonal blend unchanged (find closest to target_end_date - 364; if both seasonal_val and last_val > 0, prediction = sqrt(seasonal_val * last_val); if one is zero, prediction = max(seasonal_val, last_val); if both zero, prediction = 0). Clamp to max(0, prediction). Write to ./working/prediction.json.", "rationale": "The short_lag case shows high week-to-week variability in the most recent values (7, 0, 5, 7, 15, 55). The last value of 55 may reflect a single-week surge rather than a sustained level; averaging with the prior week (15) yields 35, a more stable estimate that is still responsive to the current seasonal rise.", "title": "Two-week mean for short-lag branch", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02"], "expected": "Gap is 14 days (<=28), triggering the short-lag branch. Prediction equals (55 + 15) / 2 = 35.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 356.9035169013593. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Geometric-mean seasonal blend for long-lag forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days,
    use the last observed value (persistence).
  - If the gap > 28 days (long-lag branch):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. Let last_val = last observed admissions value.
      d. If seasonal_val > 0 and last_val > 0: prediction = sqrt(seasonal_val * last_val).
      e. If one is zero: prediction = max(seasonal_val, last_val).
      f. If both zero: prediction = 0.
  - Clamp to max(0, prediction).

Rationale:
  In the long-lag case, the last observation is from a different seasonal phase
  (e.g., end of spring peak) while the target is in a different season (e.g.,
  fall). The seasonal anchor (same calendar period last year) captures the
  expected seasonal level, but the last observed value reflects current-year
  activity intensity. The geometric mean blends both: it preserves the seasonal
  anchor while incorporating current-year strength as a floor, preventing
  underprediction when the current season is stronger than last year's at the
  same calendar period.

Control check (sample n005):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 days > 28
  - target_last_year = 2023-11-18, seasonal_val = 123
  - last_val = 163
  - prediction = sqrt(123 * 163) = sqrt(20049) ≈ 141.6
"""

import json
import os
import math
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
        # Long-lag branch: geometric-mean seasonal blend
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx])

        if seasonal_val > 0 and last_val > 0:
            prediction = math.sqrt(seasonal_val * last_val)
        elif seasonal_val > 0 or last_val > 0:
            prediction = max(seasonal_val, last_val)
        else:
            prediction = 0.0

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
