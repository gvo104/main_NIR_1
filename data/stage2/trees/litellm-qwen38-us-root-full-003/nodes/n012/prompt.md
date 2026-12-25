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

sample_id: n012. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d000", "hypothesis": "The latest released value is the strongest signal when the target is within about 28 days, while a 364-day prior same-week value is more reliable when the latest value is months old. Using persistence on fresh origins and a seasonal blend on long-gap origins should reduce the parent's overreliance on seasonal averages on the 28 fresh origins while still using seasonality on the 7 stale origins.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date, and keep only date <= issue_date and date < target_end_date. If no rows remain, write 0. Let last_date be the maximum date and last_val its admissions (0 if empty). Set seasonal_anchor = target_end_date - Timedelta(days=364) and seasonal_val = admissions of the closest remaining date within 28 days of seasonal_anchor, ties by earlier date; if none, seasonal_val = last_val and seasonal_weight = 0. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28, forecast = last_val. Else if gap_days <= 91, persistence_weight = 0.5 and seasonal_weight = 0.5. Else persistence_weight = 0.3 and seasonal_weight = 0.7, except if seasonal_val was unavailable then forecast = last_val. For blended cases forecast = persistence_weight*last_val + seasonal_weight*seasonal_val. Replace nonfinite values with last_val, clip to 0, and write {\"prediction\": forecast} to ./working/prediction.json. Fallbacks: empty history -> 0; missing issue_date -> use target_end_date as the release cutoff; no seasonal match -> pure persistence; zero/missing last_val -> use seasonal when available.", "rationale": "The parent uses only prior-year same-week observations except when none are found, ignoring the last released value; baseline persistence n000 has MAE 6332.71 versus parent 11569.77, and the released validation lags show 28 origins at 14 days from last observation to target.", "title": "Lag-aware persistence with long-gap seasonal blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "gap_days=203, so stale blend with persistence_weight=0.3; last 2024-04-27=2337 and nearest 364-day-prior 2023-11-18=3422, forecast=0.3*2337+0.7*3422=3096.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 11569.774789915966. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recency-weighted multi-year seasonal average for weekly US influenza hospital admissions.

Mechanism: Instead of using a single year's analogue (as the parent does), this method
finds the observation closest to the same ISO week across up to 3 prior years and
computes a weighted average with exponential recency decay (0.7 per year). The most
recent year gets weight 1.0, the next gets 0.7, and the oldest gets 0.49.

This reduces variance from atypical seasons while still favoring the most recent year.
Expected improvement on long-lag origins where the target week falls in a different
seasonal phase than the last observation, and where the single-year analogue may be
unrepresentative.

Fallback: If no year's value is found within 21 days of the anchor, use persistence
(last observed value).

Deviation from plan: The plan specifies range(ty-1, ty-4, -1) which yields [ty-1, ty-2,
ty-3]. Implemented exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Determine target ISO week and year
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])  # ISO week number
    ty = int(target_iso[0])  # ISO year

    # For each prior year, find the closest observation to the same ISO week
    years_found = []  # list of (year, value) tuples, most recent first

    for Y in range(ty - 1, ty - 4, -1):
        # Compute the Saturday of ISO week tw in ISO year Y
        # Jan 4 is always in ISO week 1 of its year
        jan4 = pd.Timestamp(year=Y, month=1, day=4)
        monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
        saturday_target_week = monday_week1 + pd.Timedelta(weeks=tw - 1, days=5)

        # Find closest observation in history
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    # Fallback: persistence if no years found
    if not years_found:
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Compute recency weights: most recent year gets 1.0, next 0.7, next 0.49
        values = np.array([v for _, v in years_found], dtype=np.float64)
        weights = np.array([0.7**i for i in range(len(years_found))], dtype=np.float64)

        # Weighted average
        forecast = float(np.sum(weights * values) / np.sum(weights))

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = float(df["admissions"].iloc[-1])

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
