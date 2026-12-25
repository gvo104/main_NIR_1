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

sample_id: n017. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d001", "hypothesis": "For the 7 origins with lag 161-203, there is no recent target-season data and a single 52-week analogue can be noisy; weighting the same calendar-week value across the prior 2-3 years, with the nearest year dominant, should reduce variance and improve MAE when the nearest season is atypical.", "implementation_instructions": "Implement a standalone program with the same input/output interface. Read task.json and history.csv, parse dates, sort. Compute lag_days from last observed date to target_end_date. For lag_days <= 28, preserve the parent short-lag logic: compute analogue_value with the parent fallback chain and scale by the last observation's prior-year ratio when that prior value is finite and >0, otherwise use analogue_value. For lag_days > 28: for k=1,2,3 compute anchor_date=target_end_date-364*k days and find an admission value by exact match or within 7 days. For each found finite nonnegative value, use weight 0.6**(k-1). If total weight >0, prediction=sum(w*value)/sum(w); otherwise fall back to the parent analogue_value chain (target-364d exact/±7d, previous-year target month±1 month median, last-52 median, else 0). Replace NaN/inf with 0, clamp to 0, and write ./working/prediction.json as {\"prediction\": number}. The method is deterministic and uses only calendar date offsets, not row offsets.", "rationale": "long_lag's fixed rows show last_date 2024-04-27, target_end_date 2024-11-16, target_lag_days 203, and a single supplied target anchor 2023-11-18=3422, so the parent uses only the nearest prior-year week while earlier years in the 83-row history remain unused.", "title": "Long-lag multi-year seasonal anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "last date 2024-04-27 gives lag=(2024-11-16-2024-04-27)=203>28, so the long-lag branch runs; 2023-11-18=3422 is the nearest seasonal anchor with the largest weight, and if no earlier-year anchors are found the output is exactly 3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4946.142151755334. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio (YoY amplitude scaling): Annual analogue scaled by recent YoY ratio.

Mechanism:
1. Compute analogue_date = target_end_date - 364 days (52 weeks, same day-of-week).
   Find the analogue value using a fallback chain (exact, ±7 days, same-month median,
   last-52 median).
2. Compute lag = (target_end_date - last_observed_date).days.
3. If lag <= 28: find the 52-weeks-prior date of the last observation
   (last_date - 364 days). Look up its value in history (exact or ±7 days).
   If found and > 0, compute ratio = last_obs_value / prior_year_value.
   prediction = analogue_value * ratio. Clip at 0.
   If the prior-year counterpart is not found or is 0, fall back to raw analogue_value.
4. If lag > 28: prediction = analogue_value (no ratio applied, to avoid
   phase-mismatch bias).

Applicability: The ratio corrects for year-over-year level shifts when the
current season runs at a different intensity than last year. Most beneficial
for short-lag origins where we have a recent observation that can be compared
to its prior-year counterpart.

Deviation: None from the planner direction.
"""

import json
import os
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])
    # Within tolerance
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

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
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Step 1: Compute analogue value
    analogue_value = find_analogue_value(df, target_end_date)

    # Step 2: Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag = (target_end_date - last_observed_date).days

    # Step 3: Apply YoY ratio if lag <= 28
    if lag <= 28:
        # Find prior-year counterpart of the last observation
        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        last_obs_value = float(df["admissions"].iloc[-1])

        if prior_year_value is not None and prior_year_value > 0:
            ratio = last_obs_value / prior_year_value
            prediction = analogue_value * ratio
        else:
            # Fallback: no valid prior-year counterpart, use raw analogue
            prediction = analogue_value
    else:
        # Long lag: no ratio applied to avoid phase-mismatch bias
        prediction = analogue_value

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
