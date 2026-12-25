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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "A single year's value at the target week is noisy; averaging the same calendar week across all available years with exponential recency weighting (decay 0.7 per year) reduces variance from atypical seasons while still favoring the most recent year. Expected effect: improved robustness especially on long-lag origins where the target week falls in a different seasonal phase than the last observation, and the single-year analogue may be unrepresentative.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort ascending.\n2. Determine target ISO week: tw = target_end_date.isocalendar().week, ty = target_end_date.isocalendar().year.\n3. For each ISO year Y in range(ty-1, ty-4, -1) (i.e., ty-1, ty-2, ty-3):\n   a. Compute anchor_Y = the Saturday of ISO week tw in ISO year Y. Use pd.Timestamp(year=Y, month=1, day=1) + Timedelta(weeks=tw-1) as approximate, then find the closest Saturday in history to that date.\n   b. Find idx_Y = argmin |df['date'] - anchor_Y|; value_Y = float(df['admissions'].iloc[idx_Y]); record (Y, value_Y).\n   c. If no observation within 21 days of anchor_Y, skip that year.\n4. If no years found: fallback to persistence (last observed value).\n5. Compute recency weights: for the most recent year found (Y_max), weight = 1.0; for each year one step older, multiply by 0.7. So if years Y_max, Y_max-1, Y_max-2 are found: weights = [1.0, 0.7, 0.49].\n6. forecast = sum(weight_i * value_i) / sum(weight_i).\n7. forecast = max(0.0, forecast). Ensure finite.\n8. Write {'prediction': forecast} to ./working/prediction.json.\n\nRequired inputs: task.json (target_end_date), history.csv (date, admissions).\nFallback: if fewer than 1 year's value is found, use persistence. If history has fewer than 60 rows, still attempt the multi-year search but expect only 1 year; in that case the result equals the parent's annual analogue (graceful degradation).", "rationale": "The parent uses exactly one observation (closest to target-364d) as the entire forecast, discarding all other years' information at the same calendar week. The history spans 83-138 rows (1.6-2.6 years), meaning at least one additional year's value at the target week is typically available. Averaging across years with recency weighting uses this discarded information at no additional computational cost.", "title": "Recency-weighted multi-year seasonal average", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Target 2024-11-16 is ISO week 46. The method finds the closest observation to 2023-11-18 (value 3422) and to the nearest Saturday in ISO week 46 of 2022 (within the 83-row history starting 2022-10-01). Forecast is the 0.7-decay weighted average of at least these two yearly values, so it lies strictly between their min and max (unless they are equal)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9213.828571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue forecaster for weekly US influenza hospital admissions.

Mechanism: The influenza season repeats annually with similar timing and magnitude.
The value at the same calendar week in the prior year (target_end_date - 364 days)
is used as the point forecast. 364 days = exactly 52 weeks, preserving day-of-week
alignment (all dates are Saturdays).

Fallback: If history has fewer than 53 rows (cannot reach one year back), use
the closest observation to the same ISO week-of-year in any available year.

Deterministic, no fitting required.
"""

import json
import os
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute anchor: exactly one year (52 weeks) before target
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        # Main mechanism: find the observation closest to the anchor date
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        forecast = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        # Find same ISO week in a different year
        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            # Use the most recent observation with that week
            candidates = candidates.sort_values("date", ascending=False)
            forecast = float(candidates.iloc[0]["admissions"])
        else:
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            forecast = float(df.loc[closest_idx, "admissions"])

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)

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
