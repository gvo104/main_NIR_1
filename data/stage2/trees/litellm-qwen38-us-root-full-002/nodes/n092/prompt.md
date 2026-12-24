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

sample_id: n092. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d000", "hypothesis": "During seasonal onset the last observation lags the true trajectory. Replacing it with a linear trend extrapolation (OLS on last 4-6 weeks projected to target_end_date) in the 0.7/0.3 blend should reduce MAE on the 28 short-lag origins, particularly during the rising phase where persistence underestimates the target.", "implementation_instructions": "Read history.csv and task.json; sort by date. Compute w = (target_end_date - last_obs_date).days / 7.0. If n==0: prediction=0. If n==1: prediction=last value. If n>=2 and w<=4 (short-lag): (1) Fit OLS linear trend on the last min(6, n) observations using week-index as x and admissions as y. (2) Extrapolate the fitted line to the week index corresponding to target_end_date (i.e., x_target = (target_end_date - first_of_window).days/7). (3) trend_val = max(0, extrapolated_value). Fallback: if the extrapolated value is negative or the fit fails (zero variance in x), use last_obs_value as trend_val. (4) Compute seasonal_avg via the same multi-year same-ISO-week matching as the parent (closest Saturday within 7 days, mean of matches). Fallback: if no seasonal matches, seasonal_avg = trend_val. (5) prediction = 0.7 * trend_val + 0.3 * seasonal_avg. Clip to >= 0. If w > 4 (long-lag): retain parent's multi-year same-week average unchanged. Write finite JSON to ./working/prediction.json.", "rationale": "The short_lag case shows admissions rising from 287 to 2516 over 6 consecutive weeks (2024-10-05 through 2024-11-09). A pure last-observation persistence (2516) ignores the ~430/week upward slope. The seasonal anchor (4387 from 2023-11-25) provides the expected magnitude, and a trend extrapolation gives a better current-trajectory estimate than a single point, tightening the blend around the true target.", "title": "Trend-extrapolated short-lag seasonal blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction > 2516 (the last observation) because the positive OLS slope extrapolates above the last point, and prediction < 4387 (the 2023 seasonal value) because the seasonal component is weighted at only 0.3"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5497.588571428571. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-year seasonal target-week average blended with last observation for weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json; sort by date.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n == 0: prediction = 0. If n == 1: prediction = last value.
- If n >= 2 and w <= 4 (short-lag branch):
    (1) Determine the ISO week of target_end_date.
    (2) For each distinct calendar year in history, compute the Saturday of that ISO week.
        Find the closest history date within 7 days; collect its admissions value.
    (3) seasonal_avg = mean of all collected values.
        Fallback: if no values collected, use the last observation value.
    (4) prediction = 0.7 * last_obs_value + 0.3 * seasonal_avg.
    Clip to >= 0.
- If n >= 2 and w > 4 (long-lag branch):
    Retain parent's multi-year same-week average unchanged.
    Determine target ISO week from target_end_date.
    For each distinct calendar year in history, compute the Saturday of that ISO week.
    Find the closest history date to that Saturday; include it only if within 7 days.
    prediction = mean of collected values.
    Fallback: if no values collected, use overall median of admissions.
- Clip to >= 0. Write finite JSON.

Deviation from parent: The short-lag branch replaces the shrunken OLS trend with a
seasonal blend (0.7 * last_obs + 0.3 * multi-year same-week average). This anchors
the forecast to the expected seasonal magnitude while respecting the current year's
actual level, reducing error from pure persistence or pure seasonal extrapolation.
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def compute_seasonal_avg(df, target_end_date):
    """Compute multi-year average of the target ISO week across available prior years.

    Returns the mean of matched values, or None if no values are found.
    """
    target_iso = target_end_date.isocalendar()
    target_week = target_iso[1]  # ISO week number

    years = sorted(df["date"].dt.year.unique())

    values = []
    for year in years:
        candidate = saturday_of_iso_week(int(year), target_week)
        candidate_ts = pd.Timestamp(candidate)

        diffs = (df["date"] - candidate_ts).abs()
        min_diff = diffs.min()

        if min_diff <= pd.Timedelta(days=7):
            idx = diffs.idxmin()
            values.append(float(df["admissions"].iloc[idx]))

    if len(values) >= 1:
        return float(np.mean(values))
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short-lag branch: seasonal blend with last observation
            last_val = float(df["admissions"].iloc[-1])
            seasonal_avg = compute_seasonal_avg(df, target_end_date)

            if seasonal_avg is not None:
                prediction = 0.7 * last_val + 0.3 * seasonal_avg
            else:
                # Fallback: no seasonal values found, use last observation
                prediction = last_val
            prediction = max(0.0, prediction)

        else:
            # Long-lag branch: multi-year same-week average (unchanged from parent)
            seasonal_avg = compute_seasonal_avg(df, target_end_date)

            if seasonal_avg is not None:
                prediction = seasonal_avg
            else:
                prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)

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
