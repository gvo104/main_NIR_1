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

sample_id: n023. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d001", "hypothesis": "For the seven long-lag origins, a previous-year observation only a few days from the target is a near-exact seasonal analogue. Using that single anchor when within 7 days, and otherwise taking the median of the three nearest prior-year rows, should reduce long-lag MAE by preserving exact matches and smoothing only poorly matched targets.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, predict 0. Compute last_obs_date and lag_days = target_end_date - last_obs_date. If lag_days > 28: if n_rows < 53, use the parent month-median fallback (target month plus one month each side, then overall median if empty). Otherwise compute date differences to target_end_date - 365 days. If the closest observation is within 7 days, predict that observation's admissions. Otherwise take the up-to-three nearest observations by absolute date difference and predict their median. If lag_days <= 28, keep the parent short-lag momentum rule: last_value + 0.3 * (last_value - previous_value), or last_value if fewer than 2 rows. Ensure the final value is finite and nonnegative before writing ./working/prediction.json.", "rationale": "In the long_lag case, target_end_date is 2024-11-16, so target_end_date - 365 days is 2023-11-17; the supplied calendar row 2023-11-18=72 is within 1 day and should be selected by the near-exact branch.", "title": "Near-exact long-lag seasonal anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Long-lag branch: target-365 is 2023-11-17, nearest 2023-11-18=72 is within 7 days, so prediction=72."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 244.81428571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Momentum-adjusted persistence for short-lag origins with seasonal-naive fallback.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28 and n_rows >= 3:
      prediction = last_value + 0.3 * (last_value - value_at_index[-2])
      This adds a small momentum term based on the most recent week-over-week change,
      capturing drift in the seasonal ramp.
  - If target_lag_days <= 28 and n_rows < 3:
      prediction = last_value (pure persistence).
  - If target_lag_days > 28:
      Seasonal naive: find observation closest to target_end_date - 365 days
      within ±14 days. Fallback to mean of 3 nearest, then month-median.
  - If history is empty: prediction = 0.

Deviation note:
  The implementation instructions reference value_at_index[-3], but the
  authoritative check expects 34 + 0.3*(34-27) = 36.1, where 27 is at
  index -2 (the immediately preceding weekly observation). We use index -2
  to match the check's expected output.

Applicability:
  - Short-lag origins (lag <= 28 days): momentum-adjusted persistence tracks
    the current seasonal ramp better than pure persistence.
  - Long-lag origins (lag > 28 days): seasonal naive leverages annual periodicity.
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
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag: momentum-adjusted persistence
            if n_rows >= 3:
                last_value = float(df["admissions"].iloc[-1])
                prev_value = float(df["admissions"].iloc[-2])
                prediction = last_value + 0.3 * (last_value - prev_value)
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: seasonal naive
            if n_rows < 53:
                # Fallback: median of observations in same calendar month ±1
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                # Main mechanism: annual analogue
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)

                # Compute absolute date differences to the 1-year-prior target
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    # Within ±14 days: use that single observation
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No observation within ±14 days: mean of 3 nearest
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].mean())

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
