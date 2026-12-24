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

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "Exponentially weighting same-week values by year recency (lambda=0.5) gives the most recent season ~62% influence versus equal weight, reducing error when the upcoming season resembles the most recent one more than older seasons.", "implementation_instructions": "In the long-lag branch (w>4): (1) For each year present in history, find the same-ISO-week Saturday value (within 7 days), as the parent does. (2) Let max_year be the largest year with a valid match. (3) For each matched year y, assign weight = exp(-0.5*(max_year - y)). (4) prediction = sum(weight_i * value_i) / sum(weight_i). (5) Fallback: if no matches found, use median of all admissions (as parent does). (6) Clip to >=0. Required inputs: history.csv, task.json. No new packages needed.", "rationale": "The long_lag case has 83 rows spanning 2022-2024. The parent (n009) uses equal-weight mean across all years for the target ISO week. The 2023 same-week value is 3422; if the 2022 value is lower (typical for a milder prior season), equal weighting pulls the forecast down, underpredicting if the next season resembles 2023.", "title": "Recency-weighted multi-year seasonal for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "The prediction is closer to the 2023 same-week value (3422) than to the unweighted mean of all years' same-week values, because the 2023 weight (1.0) exceeds the 2022 weight (0.607)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5693.556996675125. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Prior-year seasonal ratio for short-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json; sort by date.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n == 0: prediction = 0. If n == 1: prediction = last value.
- If n >= 2 and w <= 4 (short-lag branch):
    (1) Determine ISO week of last_obs_date. For each prior calendar year in history
        (year < year of last_obs_date, most recent first), compute the Saturday of that
        ISO week. Find the closest history date within 7 days. Take the most recent
        such year with a valid (nonzero) match as 'prior_year'.
    (2) Compute ratio = last_obs_value / prior_year_same_week_value.
        Fallback: if no prior-year match found or value is 0, use parent's shrunken OLS.
    (3) Determine ISO week of target_end_date. Find the prior year's Saturday for
        that ISO week; find the closest history date within 7 days.
    (4) prediction = prior_year_target_value * ratio. Clip to >= 0.
        If the prior-year target-week match is not found, fall back to shrunken OLS.
- If n >= 2 and w > 4 (long-lag branch):
    Multi-year same-week average (unchanged from parent).
- Write finite JSON to ./working/prediction.json.

Deviation from parent: The short-lag branch replaces shrunken OLS with a prior-year
seasonal ratio approach. The ratio of current observation to prior-year same-week value
captures interannual intensity changes, and scaling the prior year's target-week value
by this ratio incorporates both seasonal shape and current-year severity.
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


def shrunken_ols_fallback(df, target_end_date, last_obs_date):
    """Parent's shrunken OLS: midpoint between last value and OLS trend prediction."""
    n = len(df)
    w = (target_end_date - last_obs_date).days / 7.0
    m = min(6, n)
    y = df["admissions"].iloc[-m:].values.astype(float)
    x = np.arange(m, dtype=float)

    x_mean = x.mean()
    y_mean = y.mean()
    ss_xx = np.sum((x - x_mean) ** 2)
    ss_xy = np.sum((x - x_mean) * (y - y_mean))

    if ss_xx == 0:
        trend_pred = y[-1]
    else:
        b = ss_xy / ss_xx
        a = y_mean - b * x_mean
        x_target = (m - 1) + w
        trend_pred = a + b * x_target

    last_val = float(y[-1])
    prediction = 0.5 * last_val + 0.5 * trend_pred
    return max(0.0, prediction)


def find_closest_in_history(df, target_ts, max_days=7):
    """Find the closest date in df to target_ts within max_days. Returns (index, value) or (None, None)."""
    diffs = (df["date"] - target_ts).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = diffs.idxmin()
        return idx, float(df["admissions"].iloc[idx])
    return None, None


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
            # Short-lag branch: prior-year seasonal ratio
            last_iso = last_obs_date.isocalendar()
            last_week = last_iso[1]  # ISO week number
            current_year = last_obs_date.year

            # Step 1: Find prior year's same-week value (most recent prior year with valid match)
            prior_year_val = None
            prior_year = None
            years_in_history = sorted(df["date"].dt.year.unique())

            for year in sorted(
                [y for y in years_in_history if y < current_year], reverse=True
            ):
                candidate = saturday_of_iso_week(int(year), last_week)
                candidate_ts = pd.Timestamp(candidate)
                idx, val = find_closest_in_history(df, candidate_ts, max_days=7)
                if idx is not None and val > 0:
                    prior_year_val = val
                    prior_year = year
                    break

            if prior_year_val is None:
                # Fallback to shrunken OLS
                prediction = shrunken_ols_fallback(df, target_end_date, last_obs_date)
            else:
                # Step 2: Compute ratio
                last_val = float(df["admissions"].iloc[-1])
                ratio = last_val / prior_year_val

                # Step 3: Find prior year's target-week value
                target_iso = target_end_date.isocalendar()
                target_week = target_iso[1]

                candidate = saturday_of_iso_week(int(prior_year), target_week)
                candidate_ts = pd.Timestamp(candidate)
                idx, val = find_closest_in_history(df, candidate_ts, max_days=7)

                if idx is None:
                    # Fallback to shrunken OLS
                    prediction = shrunken_ols_fallback(
                        df, target_end_date, last_obs_date
                    )
                else:
                    # Step 4: prediction = prior_year_target_value * ratio
                    prediction = val * ratio
                    prediction = max(0.0, prediction)

        else:
            # Long-lag branch: multi-year same-week average
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]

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
                prediction = float(np.mean(values))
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
