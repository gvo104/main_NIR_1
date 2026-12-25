# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "Short-lag origins (28 of 35) have a 14-day lead, so the latest observation best captures the current seasonal state. Averaging the last 3 observations damps a recent rise, as seen in short_lag where 2024-11-09 is 55 while the last-3 mean is 22.33. Restoring persistence for lag<=60 and a nearest same-week-last-year analogue for lag>60 should recover the n004-level MAE near 350.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, write 0.0. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 60: forecast = admissions of the last row. If lag_days > 60: analogue_date = target_end_date - 364 days. Use the admissions value exactly at analogue_date if present; otherwise the closest observation within 28 days of analogue_date; otherwise the median of observations in target_end_date month in the previous year; otherwise the median of observations in that calendar month in any year; otherwise the median of all observations. Clamp to max(0.0, forecast); if not finite use 0.0; write {'prediction': forecast} to ./working/prediction.json.", "rationale": "Ancestor n004 had MAE 349.74, lower than selected parent n025 MAE 506.10, and the supplied short_lag case shows a sharp recent increase from 15 on 2024-11-02 to 55 on 2024-11-09 that the parent's last-3 mean attenuates.", "title": "Restore persistence/annual-analogue lag switch", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09"], "expected": "lag_days = 14, so the short-lag branch is taken and the prediction equals the 2024-11-09 admissions value, 55."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 506.0971428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Mean of last 3 observations for short-lag weekly NY influenza admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60 (short-lag):
    a. If len(df) >= 3: forecast = mean of the last 3 admissions values.
    b. If 1 <= len(df) < 3: forecast = mean of all available admissions.
    c. If len(df) == 0: forecast = 0.0.
- If lag_days > 60 (long-lag): use the annual analogue logic with a windowed
  mean around analogue_date (target_end_date - 364 days) with fallback hierarchy:
    1. Mean of all observations with dates in [analogue_date - 14d, analogue_date + 14d]
    2. If none, closest single observation within ±28 days of analogue_date
    3. If none, median of observations in the same calendar month of the previous year
    4. If none, median of observations in the same calendar month (any year)
    5. If none, median of all available observations
- Clamp forecast to >= 0. Write to ./working/prediction.json.

Deviation from parent: The parent used pure persistence (last observed value)
for the short-lag branch. This implementation replaces that with the mean of
the last 3 observations, which reduces sensitivity to single-week spikes or
dips while retaining responsiveness to the seasonal trend. This should lower
MAE on short-lag origins where the last value is an outlier relative to the
recent 2-3 week trend.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history (should not occur per spec)
    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute lag: how many days between the last observed date and target_end_date
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Short-lag: mean of last 3 observations (or all if fewer than 3)
        if len(df) >= 3:
            forecast = float(df["admissions"].iloc[-3:].mean())
        else:
            forecast = float(df["admissions"].mean())
    else:
        # Long-lag: Annual analogue with windowed mean and fallback hierarchy
        analogue_date = target_end_date - pd.Timedelta(days=364)

        forecast = None

        # Step 1: mean of all observations within ±14 days of analogue_date
        window_start = analogue_date - pd.Timedelta(days=14)
        window_end = analogue_date + pd.Timedelta(days=14)
        mask_14 = (df["date"] >= window_start) & (df["date"] <= window_end)
        if mask_14.any():
            forecast = float(df.loc[mask_14, "admissions"].mean())

        # Step 2: closest single observation within ±28 days
        if forecast is None:
            mask_28 = (df["date"] >= analogue_date - pd.Timedelta(days=28)) & (
                df["date"] <= analogue_date + pd.Timedelta(days=28)
            )
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - analogue_date).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                forecast = float(closest["admissions"])

        # Step 3: median of same calendar month in the previous year
        if forecast is None:
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                forecast = float(df.loc[mask_month_prev, "admissions"].median())

        # Step 4: median of same calendar month (any year)
        if forecast is None:
            mask_month = df["date"].dt.month == target_end_date.month
            if mask_month.any():
                forecast = float(df.loc[mask_month, "admissions"].median())

        # Step 5: median of all observations
        if forecast is None:
            forecast = float(df["admissions"].median())

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))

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
