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

sample_id: n044. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d000", "hypothesis": "During seasonal transitions, the ratio of the current observation to the prior year's same-week value captures interannual intensity. Scaling the prior year's target-week value by this ratio yields a forecast that incorporates both seasonal shape and current-year severity, outperforming raw 6-week OLS extrapolation which ignores seasonality entirely.", "implementation_instructions": "Read history.csv and task.json. Compute w = (target_end_date - last_obs_date).days/7. If w <= 4 (short-lag branch): (1) Determine the ISO week of last_obs_date. For each prior calendar year in history, compute the Saturday of that ISO week using the same saturday_of_iso_week logic as the parent. Find the closest history date within 7 days; take the most recent such year as 'prior_year'. (2) Compute ratio = last_obs_value / prior_year_same_week_value. Fallback: if no prior-year match found (distance > 7 days or value is 0), fall back to the parent's shrunken OLS (0.5*last_val + 0.5*trend_pred). (3) Determine the ISO week of target_end_date. Find the prior year's Saturday for that ISO week; find the closest history date within 7 days. (4) prediction = prior_year_target_value * ratio. Clip to >= 0. If the prior-year target-week match is not found, fall back to the parent's shrunken OLS. For w > 4 (long-lag branch), retain the parent's multi-year same-week average unchanged. Write finite JSON to ./working/prediction.json.", "rationale": "The parent's short-lag branch (28 of 35 origins) uses only the last 6 raw observations for OLS, discarding all seasonal structure. In the short_lag case, the last 6 values (287, 261, 548, 1070, 1440, 2516) show rapid onset; the OLS slope (~434/week) extrapolates to ~2975 at target, but the prior year's target-week value (4387) scaled by the ratio 2516/2776≈0.906 gives ~3975, reflecting that the season is still well below last year's peak trajectory.", "title": "Prior-year seasonal ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Enters prior-year ratio branch: ratio = 2516/2776 ≈ 0.906, prediction ≈ 4387 * 0.906 ≈ 3975 (within ±50 of 3975)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5950.380136054422. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Shrunken short-lag OLS trend with multi-year seasonal long-lag fallback for weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json; sort by date.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n == 0: prediction = 0. If n == 1: prediction = last value.
- If n >= 2 and w <= 4 (short-lag branch):
    Fit OLS on last min(6, n) observations with x = 0..m-1.
    Compute trend_pred = a + b * ((m-1) + w).
    prediction = 0.5 * last_val + 0.5 * trend_pred (midpoint between persistence and full OLS extrapolation).
    This halves slope-driven overshoot while retaining onset direction.
- If n >= 2 and w > 4 (long-lag branch):
    Determine target ISO week from target_end_date.
    For each distinct calendar year in history, compute the Saturday of that ISO week.
    Find the closest history date to that Saturday; include it only if within 7 days.
    prediction = mean of collected values.
    Fallback: if no values collected, use overall median of admissions.
- Clip to >= 0. Write finite JSON.

Deviation from parent: The short-lag branch replaces the unshrunken OLS extrapolation
with the midpoint between the last observed value and the OLS trend prediction.
This reduces overshoot on flat or noisy origins while preserving directional signal.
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
            # Short-lag branch: shrunken OLS (midpoint of last value and OLS trend)
            m = min(6, n)
            y = df["admissions"].iloc[-m:].values.astype(float)
            x = np.arange(m, dtype=float)

            x_mean = x.mean()
            y_mean = y.mean()
            ss_xx = np.sum((x - x_mean) ** 2)
            ss_xy = np.sum((x - x_mean) * (y - y_mean))

            if ss_xx == 0:
                # Degenerate case (shouldn't happen with m >= 2)
                trend_pred = y[-1]
            else:
                b = ss_xy / ss_xx
                a = y_mean - b * x_mean
                x_target = (m - 1) + w
                trend_pred = a + b * x_target

            last_val = float(y[-1])
            prediction = 0.5 * last_val + 0.5 * trend_pred
            prediction = max(0.0, prediction)

        else:
            # Long-lag branch: multi-year same-week average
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
