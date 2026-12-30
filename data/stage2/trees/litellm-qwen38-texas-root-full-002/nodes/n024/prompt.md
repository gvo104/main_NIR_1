# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n024. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d000", "hypothesis": "For origins within 28 days of the latest observation, the parent's last value preserves current level but discards recent momentum. Adding a damped 4-week slope should reduce MAE when admissions are clearly rising or falling, while producing nearly the same persistence forecast when the slope is absent or flat, and it creates date-specific forecasts rather than sticky repeated values.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Sort by date and keep only date <= target_end_date. If empty, prediction=0.0. Let last be the final row and lag=(target_end_date-last.date).days. If lag <= 28: find the row closest to last.date - 28 days, accepting it only if within 14 days. If no such row exists, prediction=last.admissions. If found, if (last.date-old.date).days == 0 set slope=0 to avoid a zero denominator; otherwise slope=(last.admissions-old.admissions)/((last.date-old.date).days/7). prediction=last.admissions + 0.5*slope. If lag > 28: use the parent's long rule, anchor=target_end_date-365 days, nearest row within 14 days, tie earlier; if none, use last.admissions. Clip prediction to >=0 and write {\"prediction\": prediction} to ./working/prediction.json.", "rationale": "n001's 3-week mean MAE of 685.6 is much worse than n000 persistence MAE of 514.3, so averaging old levels is harmful, but the fixed short_lag recent rows show a positive 4-week change from 79 on 2024-10-12 to 182 on 2024-11-09, a momentum signal the parent's last-value branch discards.", "title": "Damped 4-week trend for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-12", "2024-11-09"], "expected": "lag=14 uses short branch; old=79 on 2024-10-12, last=182 on 2024-11-09, slope=25.75/week, damped correction=12.875, prediction=194.875."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 529.8. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Wider seasonal window with persistence fallback for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation,
  forecast the most recent observed admission value (persistence / last value).
- If the gap exceeds 28 days:
  1. Compute anchor = target_end_date - 365 days.
  2. Find all rows in df whose date is within 14 days of anchor.
  3. If at least one exists, select the one closest to anchor (tie-break: earlier date);
     prediction = that row's admissions value.
  4. Fallback: if no row is within 14 days of anchor, prediction = last_value (persistence).
- Output is clipped to nonnegative.

Deviation from parent:
- Expanded the prior-year search window from 7 to 14 days to find valid seasonal
  matches for long-lag origins where the exact prior-year week is missing from
  the released history.
- Replaced the median-of-last-12 fallback with persistence (last value) to avoid
  using data from a different season (e.g., peak-season values of 200-300+ when
  the target is in off-season with values near 0-50).
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Main mechanism: last observed value (persistence)
            prediction = df["admissions"].iloc[-1]
        else:
            # Long lag: find nearest prior-year observation within 14 days
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                # Fallback: persistence (last value)
                prediction = df["admissions"].iloc[-1]

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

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
