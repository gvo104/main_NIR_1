# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n038. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d000", "hypothesis": "The last observation is the strongest single predictor for the next 1-2 weeks during an active flu season. Smoothing with older values via EWA introduces downward bias when the season is accelerating (as seen in the short_lag case where values jump from 101 to 347). Expected effect: recover approximately 88 MAE points lost by the EWA change, returning toward the n008 baseline of 403.", "implementation_instructions": "In the gap <= 28 branch, replace the exponentially weighted average computation with: prediction = float(df['admissions'].iloc[-1]). Keep all other logic unchanged (gap computation, seasonal branch for gap > 28, fallbacks). Required inputs: ./input/task.json for target_end_date, ./input/history.csv for the last observation value. Fallback: if df is empty, output 0.0. Ensure prediction is finite and nonnegative via the existing guard.", "rationale": "n008 (pure persistence hybrid) scored MAE 403.29 while n018 (EWA hybrid, the current parent) scored 491.28. Since 28 of 35 origins have gap=14 days and both use identical long-lag logic, the entire 88-point degradation comes from the short-lag EWA branch. The short_lag case illustrates the issue: last 3 values are 113, 101, 347; EWA gives (113+202+1388)/7≈243, pulling the forecast well below the last observation of 347 which is likely more representative of the imminent week.", "title": "Revert to pure persistence for short gap", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "Prediction equals 347, the admissions value at 2024-11-09 (the last observation), since gap=14<=28 triggers pure persistence."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 491.27755102040817. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-aware hybrid with exponentially weighted recent average for short gap.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use an exponentially weighted average of the last min(3, n)
  observations. Weights [1, 2, 4] are assigned from oldest to newest among
  the selected observations, so the most recent value gets the highest weight
  while still smoothing single-week spikes.
  - n >= 3: prediction = (v1*1 + v2*2 + v3*4) / 7
  - n == 2: prediction = (v1*1 + v2*2) / 3
  - n == 1: prediction = v1
  - n == 0: prediction = 0.0
- If gap > 28: the series is in a different seasonal phase, so a
  same-period-last-year signal is needed. Find all history rows matching
  (month == target_month) AND (week_of_month == target_wom) where
  week_of_month = ceil(day_of_month / 7). Prediction = mean of matches.
  If no matches, find the observation closest to (target_end_date - 364 days)
  within ±14 days and use its value. If still no match, use overall mean.

Deviation from parent: The short-lag branch (gap <= 28) is changed from pure
persistence to an exponentially weighted average of the last up to 3
observations, reducing over-reaction to single-week spikes.

Fallback: if history is empty, output 0.0. Ensure prediction is finite and
nonnegative.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Exponentially weighted average of last min(3, n) observations
        n = len(df)
        if n == 0:
            prediction = 0.0
        elif n == 1:
            prediction = float(df["admissions"].iloc[-1])
        elif n == 2:
            v1 = float(df["admissions"].iloc[-2])
            v2 = float(df["admissions"].iloc[-1])
            prediction = (v1 * 1 + v2 * 2) / 3.0
        else:
            v1 = float(df["admissions"].iloc[-3])
            v2 = float(df["admissions"].iloc[-2])
            v3 = float(df["admissions"].iloc[-1])
            prediction = (v1 * 1 + v2 * 2 + v3 * 4) / 7.0
    else:
        # Seasonal branch: same-period-last-year signal
        M = target_end_date.month
        W = week_of_month(target_end_date.day)

        # Add month and week-of-month columns to history
        df["month"] = df["date"].dt.month
        df["dom"] = df["date"].dt.day
        df["wom"] = df["dom"].apply(week_of_month)

        # Find all rows matching target month and week-of-month
        matches = df[(df["month"] == M) & (df["wom"] == W)]

        if len(matches) > 0:
            prediction = float(matches["admissions"].mean())
        else:
            # Fallback: find observation closest to (target_end_date - 364 days)
            # within ±14 days
            annual_date = target_end_date - pd.Timedelta(days=364)
            candidates = df[
                (df["date"] >= annual_date - pd.Timedelta(days=14))
                & (df["date"] <= annual_date + pd.Timedelta(days=14))
            ]
            if len(candidates) > 0:
                # Pick the closest observation to the annual date
                closest_idx = (candidates["date"] - annual_date).abs().idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Further fallback: overall mean of available history
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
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
