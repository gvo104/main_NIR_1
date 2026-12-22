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

sample_id: n019. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d001", "hypothesis": "The pure same-week-last-year lookup discards the current season's level. For fresh origins, the ratio of the latest week to its own same-week-last-year equivalent estimates how much stronger or weaker the current year is, and scaling the target anchor by that ratio should reduce error when year-to-year intensity changes. For stale origins, the ratio is unreliable, so retain the unadjusted anchor.", "implementation_instructions": "Read ./input/task.json for target_end_date and ./input/history.csv. Sort by date. If history is empty, prediction=0. Compute latest_date, latest_val, and lag_days=(target_end_date-latest_date).days, treating negative values as 0. Find the closest history row to target_end_date-364 days; if none is within 28 days, anchor_val=None, otherwise anchor_val is its admissions. If lag_days > 28, prediction=anchor_val if anchor_val is not None else latest_val. If lag_days <= 28, find the closest row to latest_date-364 days; let denom be its admissions if present and finite, otherwise 0. If denom > 0, ratio=latest_val/denom clipped to [0.25, 4.0], base=anchor_val if anchor_val is not None else latest_val, and prediction=base*ratio. If denom <= 0 or missing, prediction=latest_val. Clamp to a finite nonnegative number and write ./working/prediction.json with key prediction. Fallbacks: missing anchor uses latest_val; zero or missing denominator uses latest_val; nonfinite admissions are treated as 0 and ignored for closest-row lookup.", "rationale": "In short_lag the parent would use 2023-11-25=178 for target 2024-11-23, while the latest week 2024-11-09=55 is only 62.5% of its prior-year counterpart 2023-11-11=88, indicating the prior-year anchor may be too high if current intensity persists.", "title": "YoY ratio-adjusted seasonal anchor", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "lag_days=14 <= 28; anchor=178 from 2023-11-25, latest=55 from 2024-11-09, denominator=88 from 2023-11-11, so prediction=178*55/88=111.25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 532.7142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal naive: same week last year lookup.

Mechanism: Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).
Find the row in history whose date is closest to target_last_year and use its
admissions value as the forecast. Clamp to >= 0.

Rationale: The parent's linear trend extrapolation (MAE 392.84) underperforms
the persistence baseline (370.46), indicating that short-window OLS extrapolation
is unreliable for this series. The dominant signal in weekly flu admissions is
the annual seasonal cycle. A same-week-last-year lookup captures this directly
without fitting a potentially misleading slope. Since the series is weekly with
Saturday dates, 364 days (52 weeks) aligns to the same weekday, making the
lookup exact when the date is present in history.

Fallback: If history has zero rows, prediction = 0.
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Same week last year: exactly 52 weeks = 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to target_last_year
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
