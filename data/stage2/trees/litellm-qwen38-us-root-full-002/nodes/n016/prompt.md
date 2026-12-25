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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "For the 28 lag-14 origins, the current season's amplitude is better estimated by several recent current/prior-year ratios than by the last observation alone; a recency-weighted ratio applied to the target analogue should lower ratio noise and MAE when the season's level shifts week-to-week.", "implementation_instructions": "Implement a standalone program that reads ./input/task.json and ./input/history.csv, parses dates, sorts by date, and uses only rows with date <= last observed date. Compute target_end_date, last_date, lag_days=(target_end_date-last_date).days. Compute analogue_value with the parent fallback chain: exact target_end_date-364d, then closest within 7d, then median of previous-year rows in target month±1 month, then median of last 52 rows, else 0. If lag_days <= 28: take up to the 8 most recent historical rows whose dates are within 56 days of last_date. For each row date d, prior_date=d-364d; look up prior value exact or within 7d. If prior value is finite and >0, add ratio=admissions/prior_value with weight exp(-0.5*floor((last_date-d)/7)). If weighted denominator >0, weighted_ratio=sum(w*r)/sum(w); else fall back to the parent single last-observation ratio if its prior value is >0, otherwise analogue_value. prediction=analogue_value*weighted_ratio. If lag_days > 28, prediction=analogue_value. Replace NaN/inf with 0, clamp to 0, and write ./working/prediction.json as {\"prediction\": number}.", "rationale": "The parent source computes ratio only from df.iloc[-1] and its prior-year counterpart, while short_lag's recent rows show a strong ramp (287 to 2516) and supplied prior-year rows 2023-11-11=2776 and target analogue 2023-11-25=4387, indicating multiple usable YoY pairs near the target.", "title": "Recency-weighted YoY ratio for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "lag=(2024-11-23-2024-11-09)=14, so the short-lag branch runs; the ratio set includes 2024-11-09=2516 compared with 2023-11-11=2776, and the target analogue is the 2023-11-25 value 4387; prediction is finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
