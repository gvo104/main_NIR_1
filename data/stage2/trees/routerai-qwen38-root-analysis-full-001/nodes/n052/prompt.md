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

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "For target_lag_days<=14, the target week's 52-week analogue and the ratio of the last observation to its own 52-week analogue contain seasonal phase and current intensity that persistence discards. Blending this estimate with persistence should reduce MAE on the 28 short-lag origins when the season is rising/falling or current-year intensity differs from last year, with minimal harm when analogues are missing because the blend falls back to persistence.", "implementation_instructions": "Read task.json and history.csv; sort by date. If no rows output 0.0; if one row output its admissions. Compute last_date and target_lag_days=(target_end_date-last_date).days. For target_lag_days<=14: persist=last admissions. Locate target_analogue as the row closest to target_end_date-364 days and within 7 days; locate recent_analogue as the row closest to last_date-364 days and within 7 days. If both exist and recent_analogue>0, set R=clip(persist/recent_analogue,0.5,2.0) and seasonal=target_analogue*R; otherwise seasonal=persist. prediction=0.5*persist+0.5*seasonal. If prediction is nonfinite, use persist. For target_lag_days>14, keep the parent long-lag full-season ratio code unchanged. Finally force finite nonnegative output.", "rationale": "In the supplied short_lag case, 2024-11-09 is 2516, its 364-day analogue 2023-11-11 is 2776, and the target analogue 2023-11-25 is 4387, so raw persistence at 2516 ignores the higher target-phase seasonal value and the current/last-year intensity ratio.", "title": "Short-lag blended seasonal-ratio analogue", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "short_lag branch: persist=2516 from 2024-11-09; seasonal=4387*clip(2516/2776,0.5,2.0) approx 3975 using 2023-11-25 and 2023-11-11; prediction is 0.5*2516+0.5*seasonal approx 3246."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6621.542857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Long-lag full-season intensity ratio for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Use persistence (last observed value).
- Long-lag regime (target_lag_days > 14):
  1. Find the target's annual analogue: row closest to target_end_date - 364 days -> A.
  2. Define season window: rows from A_date to min(last_date, A_date + 210 days).
  3. For each season row y, find the nearest row x to y.date - 364 days within 7 days.
     If x.admissions > 0, compute ratio = y.admissions / x.admissions.
  4. If at least 3 valid ratios exist: R = median(ratios), clip R to [0.5, 2.0],
     prediction = A * R.
     Otherwise: prediction = A (if A > 0), else median of last 52 values,
     else median of all values.
- For n_rows < 55 in long-lag: use A if found and > 0, else median of all values.
- Zero rows: 0.0. One row: that value.

This improves on the parent by using the full season of available observations
to compute the year-over-year intensity ratio, rather than only the last 4 rows.
This captures the full-season intensity pattern rather than a short terminal tail.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: full-season intensity ratio
            if n_rows >= 55:
                # Step 1: Find target's annual analogue
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A_date = df.loc[target_analogue_idx, "date"]
                A = float(df.loc[target_analogue_idx, "admissions"])

                # Step 2: Define season window
                season_end = min(last_observed_date, A_date + pd.Timedelta(days=210))
                season_mask = (df["date"] >= A_date) & (df["date"] <= season_end)
                season_rows = df[season_mask]

                # Step 3: For each season row, find its annual analogue within 7 days
                ratios = []
                for _, row in season_rows.iterrows():
                    obs_date = row["date"]
                    obs_value = float(row["admissions"])
                    analogue_date = obs_date - pd.Timedelta(days=364)
                    date_diffs = (df["date"] - analogue_date).abs()
                    analogue_idx = date_diffs.idxmin()
                    # Check if within 7 days
                    if date_diffs[analogue_idx] <= pd.Timedelta(days=7):
                        analogue_value = float(df.loc[analogue_idx, "admissions"])
                        if analogue_value > 0:
                            ratios.append(obs_value / analogue_value)

                # Step 4: Compute prediction
                if len(ratios) >= 3:
                    R = float(np.median(ratios))
                    R = max(0.5, min(2.0, R))
                    prediction = A * R
                else:
                    if A > 0:
                        prediction = A
                    else:
                        if n_rows >= 52:
                            prediction = float(df["admissions"].iloc[-52:].median())
                        else:
                            prediction = float(df["admissions"].median())
            else:
                # n_rows < 55: use A if found and > 0, else median of all values
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A = float(df.loc[target_analogue_idx, "admissions"])
                if A > 0:
                    prediction = A
                else:
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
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
