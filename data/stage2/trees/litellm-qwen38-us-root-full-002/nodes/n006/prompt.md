# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "For short-lag origins (28 of 35), the last observation is only 14 days before the target, so a linear trend extrapolation on the most recent 6 weeks captures the current trajectory far better than a 52-week-prior seasonal analogue. For long-lag origins (>28 days), the annual analogue remains the best available signal since no recent data is near the target.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. Compute lag = (target_end_date - last_observed_date).days. 3. If lag <= 28: take the last 6 rows of history. Fit OLS linear regression with x = day offset from first of the 6 (0,7,14,21,28,35) and y = admissions. Extrapolate to x = lag (days from last obs to target). prediction = intercept + slope * (35 + lag). Clip at 0. If fewer than 3 rows available, fall back to the last observed value. 4. If lag > 28: use the annual analogue (target_end_date - 364 days) with the same fallback chain as the parent (exact match, ±7 days, same-month median, last-52 median). 5. Write prediction to ./working/prediction.json.", "rationale": "The parent (annual analogue, MAE 9213.83) performs worse than the simple persistence baseline (MAE 6332.71), indicating that discarding the most recent observations on the 28 short-lag origins is the primary source of error.", "title": "Recent trend extrapolation with seasonal fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-05", "2023-11-25"], "expected": "Prediction is strictly greater than 2516 (the last observed value on 2024-11-09) because the 6-week trend is strongly upward (287→2516), so the linear extrapolation 2 weeks ahead exceeds the last point."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9213.828571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual analogue: same Saturday 52 weeks prior.

Mechanism: Compute analogue_date = target_end_date - 364 days (exactly 52 weeks,
preserving day-of-week). Find the row in history.csv whose date equals
analogue_date. prediction = that row's admissions.

Fallbacks (in order):
1. Exact date match on analogue_date.
2. Closest date within ±7 days of analogue_date.
3. Median of rows whose dates fall in the same calendar month ±1 month of the
   previous year (target_end_date.year - 1).
4. Median of the last 52 rows in history.

Applicability: Most useful for long-lag origins where no recent data exists
near the target. For short-lag origins, provides a seasonal reference that
may differ from the current season's amplitude.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute analogue date: 364 days before target (52 weeks, same day of week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    prediction = None

    # Fallback 1: Exact match on analogue_date
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        prediction = float(exact.iloc[0]["admissions"])
    else:
        # Fallback 2: Closest date within ±7 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=7)
        candidates = df[mask]
        if len(candidates) > 0:
            closest_idx = date_diffs[mask].idxmin()
            prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback 3: Median of rows in same calendar month ±1 month of previous year
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            months_in_range = set()
            for offset in [-1, 0, 1]:
                m = (target_month + offset - 1) % 12 + 1
                months_in_range.add(m)

            mask3 = (df["date"].dt.month.isin(months_in_range)) & (
                df["date"].dt.year == prev_year
            )
            candidates3 = df[mask3]
            if len(candidates3) > 0:
                prediction = float(candidates3["admissions"].median())
            else:
                # Fallback 4: Median of last 52 rows
                last52 = df.tail(52)
                prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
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
