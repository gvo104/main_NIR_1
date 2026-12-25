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

sample_id: n013. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "At 14-day leads, the change over the last 2-3 weekly observations often contains short-term momentum during a flu-season rise or decline. A damped slope from the last three points should improve forecasts when that slope is stable, while persistence/seasonal fallbacks protect against noisy or stale inputs.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date, and keep only date <= issue_date and date < target_end_date. If empty, write 0. Let last_date and last_val be the final observation. If (target_end_date - last_date).days <= 28, select the last three observations; if at least three exist and their first-to-last date span is >0, compute weeks_span=(last_date-first_date).days/7 and slope=(last_val-first_val)/weeks_span. Let horizon_weeks=(target_end_date-last_date).days/7 and forecast=last_val + 0.5*slope*horizon_weeks. If fewer than three observations are available, weeks_span is zero, slope/horizon is nonfinite, or forecast < 0, use the fallback. Fallback: seasonal_anchor=target_end_date-Timedelta(days=364); use the closest history value within 28 days of seasonal_anchor if present, otherwise last_val. If (target_end_date - last_date).days > 28, use the fallback directly. Replace nonfinite forecast with the fallback, clip to 0, and write ./working/prediction.json. Fallbacks: no history -> 0; missing issue_date -> cutoff target_end_date; no seasonal match -> last_val.", "rationale": "short_lag recent_rows show 2024-10-26=1070, 2024-11-02=1440, and 2024-11-09=2516, a clear positive recent slope, while the parent would rely on prior-year same-calendar-week values such as 2023-11-25=4387 and discard this fresh movement.", "title": "Damped recent trend with seasonal fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "fresh trend branch uses values 1070,1440,2516; span=2 weeks, slope=723, horizon=2 weeks, forecast=2516+0.5*723*2=3239.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
