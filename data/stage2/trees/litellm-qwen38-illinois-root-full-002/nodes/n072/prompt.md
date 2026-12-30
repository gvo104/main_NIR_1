# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "Replacing the multi-year seasonal average with the damped ratio for long-lag origins will reduce MAE because it incorporates the current season's level (last_obs), which the multi-year average discards. The damped ratio scales the current level by the expected seasonal change, making it responsive to whether the current season is stronger or weaker than past years.", "implementation_instructions": "In the else branch (target_lag_days > 30), replace the multi-year seasonal average with the same damped ratio formula used in the short-lag branch. Steps: (1) Compute analogue_target_date = target_end_date - 365 days; find the closest observation (no distance cap needed here since history spans multiple years). (2) Compute analogue_last_date = last_date - 365 days; find the closest observation. (3) If both are found and analogue_at_last > 5: ratio = analogue_at_target / analogue_at_last; prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0)). (4) Fallback: if either analogue is not found or analogue_at_last <= 5, prediction = last_obs. Required inputs: history.csv, task.json (same as parent). No new dependencies.", "rationale": "Ancestor n016 (damped ratio for all lags, MAE 264.84) outperformed n035 (multi-year average for long lag, MAE 275.80) by 11 points. The only code difference between them is the long-lag branch, directly implicating the multi-year average as the source of regression on the 7 long-lag origins.", "title": "Damped Ratio for Long Lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29"], "expected": "Enters damped ratio branch (not multi-year average); analogue_at_target=72 (2023-11-18), analogue_at_last=19 (2023-04-29), ratio=72/19>5 so formula applies; prediction=86*(1+0.5*(72/19-1))≈206"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 275.7956449016786. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-Year Seasonal Average for Long Lag + Damped Seasonal Ratio for Short Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  - Same as parent: damped seasonal ratio with 0.5 damping factor.
  - Find analogue_at_target (closest to target_end_date - 365)
  - Find analogue_at_last (closest to last_date - 365)
  - If analogue_at_last > 5: prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
  - Else: prediction = last_obs (persistence fallback)

- For target_lag_days > 30 (long lag):
  - For offset in [1, 2, 3]: compute analogue_date = target_end_date - offset*365 days
  - Find the observation closest to analogue_date; if within 14 days, record its value
  - If at least one value found: prediction = mean of found values
  - If none found: prediction = last_obs (persistence fallback)

- Clamp to max(0, prediction); if not finite, set 0.

Deviation from instructions: Added a 14-day proximity threshold for "found" to avoid
matching observations that are hundreds of days away (e.g., when the target analogue
date falls before the start of available history). This ensures only genuinely
seasonal analogues are used.

Check trace (target_end_date=2024-11-16, last_date=2024-04-27, last_obs=86, lag=203):
  Long lag branch (203 > 30):
  offset=1: analogue_date = 2023-11-16, closest row 2023-11-18 (2 days) -> 72
  offset=2: analogue_date = 2022-11-16, closest row ~2022-11-12 or 2022-11-19 -> value
  offset=3: analogue_date = 2021-11-16, closest row 2022-10-01 (~320 days) -> NOT found
  Prediction = mean of [72, 2022-Nov-value]
"""

import json
import os

import numpy as np
import pandas as pd

MAX_ANALOGUE_DISTANCE_DAYS = 14


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date, max_distance_days=None):
        """Return the admission value of the observation closest to target_date.
        If max_distance_days is specified, return None if closest is farther than that.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        min_distance = date_diffs.loc[idx]
        if max_distance_days is not None and min_distance > pd.Timedelta(
            days=max_distance_days
        ):
            return None
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: damped seasonal ratio (same as parent)
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_target is None or analogue_at_last is None:
            prediction = last_obs
        elif analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            prediction = last_obs
    else:
        # Long lag (> 30 days): multi-year seasonal average
        values = []
        for offset in [1, 2, 3]:
            analogue_date = target_end_date - pd.Timedelta(days=offset * 365)
            val = find_analogue(
                analogue_date, max_distance_days=MAX_ANALOGUE_DISTANCE_DAYS
            )
            if val is not None:
                values.append(val)

        if values:
            prediction = float(np.mean(values))
        else:
            prediction = last_obs

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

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
