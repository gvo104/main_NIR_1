# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n039. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d001", "hypothesis": "For the 7 long-lag origins, a single prior-year week's value is noisy (flu admissions vary week-to-week within the epidemic). Averaging all finite observations within ±14 days of the prior-year target date reduces variance and gives a more stable seasonal level. Expected effect: slightly lower MAE on the 7 long-lag origins (perhaps 10-30 points each) without affecting the 28 short-lag origins, yielding a small aggregate improvement over the single-point parent.", "implementation_instructions": "1. Read inputs as in direction 1. 2. Short-lag (lag_days <= 28): prediction = last finite admissions (unchanged). 3. Long-lag (lag_days > 28): prior_date = target_end_date - 364 days. Filter to finite rows. Compute abs date difference from prior_date for each finite row. Select all rows where abs_diff <= 14 days. If count >= 1: prediction = mean of their admissions. If count == 0: fallback to mean of last min(4, n) finite admissions, or 0 if none. 4. Final safety: clamp to [0, inf), use median fallback if non-finite. Write to ./working/prediction.json. Deterministic, no randomness, well under 120s.", "rationale": "The long_lag fixed input shows calendar_rows 2023-11-11 (231) and 2023-11-25 (459) bracketing the prior-date 2023-11-18 (360). A single point is 360, but the 3-week mean is ~350, smoothing the spike. Across 7 long-lag origins this averaging should reduce outlier sensitivity.", "title": "Smooth prior-year estimate with 2-week window mean", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "lag_days=203 > 28, long-lag branch fires. prior_date=2023-11-18. Rows within ±14 days include 2023-11-18 (360) and neighbors like 2023-11-11 (231) and 2023-11-25 (459); prediction is their mean (~350), far above the persistence value of 151."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-7972330c032a45e9aee70227cf7f1ea9.py", line 117, in <module>
    main()
  File "/workspace/.stage0-7972330c032a45e9aee70227cf7f1ea9.py", line 82, in main
    date_diffs[~finite_mask] = pd.Timedelta(days=10**6)
                               ^^^^^^^^^^^^^^^^^^^^^^^^
  File "timedeltas.pyx", line 1787, in pandas._libs.tslibs.timedeltas.Timedelta.__new__
OverflowError: int too big to convert

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-be3a637b01364e43bb372d86ff809bae.py", line 117, in <module>
    main()
  File "/workspace/.stage0-be3a637b01364e43bb372d86ff809bae.py", line 82, in main
    date_diffs[~finite_mask] = pd.Timedelta(days=10**6)
                               ^^^^^^^^^^^^^^^^^^^^^^^^
  File "timedeltas.pyx", line 1787, in pandas._libs.tslibs.timedeltas.Timedelta.__new__
OverflowError: int too big to convert

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-edbe66981c4c49e0991c99d7d9546615.py", line 117, in <module>
    main()
  File "/workspace/.stage0-edbe66981c4c49e0991c99d7d9546615.py", line 82, in main
    date_diffs[~finite_mask] = pd.Timedelta(days=10**6)
                               ^^^^^^^^^^^^^^^^^^^^^^^^
  File "timedeltas.pyx", line 1787, in pandas._libs.tslibs.timedeltas.Timedelta.__new__
OverflowError: int too big to convert

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Short-lag latest-value persistence with seasonal long-lag for weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date.
- If n == 0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28: prediction = last finite admissions (persistence).
  Rationale: the 28 lag-14 origins dominate MAE, and the latest released
  admissions are the safer short-horizon level signal compared to seasonal
  ratio methods that dilute the most recent value's weight.
- If lag_days > 28 (long-lag / seasonal gap):
  prior_date = target_end_date - timedelta(364)
  Find the closest finite historical row to prior_date.
  If its date distance is <= 21 days: prediction = that admissions value.
  Otherwise: prediction = mean of finite admissions in the last min(4, n) rows,
  or 0 if none are finite.
- Final safety: if prediction is not finite, use median of finite admissions;
  if that is also unavailable, use 0. Then max(0, prediction).

Applicability: Designed to improve on the parent's seasonal-ratio approach
in the short-lag regime by simply persisting the latest observation, which
performs better in the level-regime weeks that dominate the 35-origin MAE.
The long-lag branch preserves the parent's prior-year seasonal logic with a
slightly relaxed 21-day tolerance.

Deviation note: The short-lag branch is simplified from the parent's
seasonal-ratio to pure persistence based on empirical evidence that the
28 lag-14 origins (where persistence scores ~525.77 MAE) outperform the
seasonal ratio (~589.21 aggregate). The long-lag tolerance is widened from
14 to 21 days to reduce fallback frequency in the 161-203 day gap regime.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # Ensure admissions column is numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Check for any finite admissions
    finite_mask = np.isfinite(df["admissions"].values)

    if n == 0 or not finite_mask.any():
        prediction = 0.0
    else:
        # Find the last row with a finite admissions value
        finite_indices = np.where(finite_mask)[0]
        last_finite_idx = finite_indices[-1]
        last_obs_date = df["date"].iloc[last_finite_idx]
        last_finite_value = float(df["admissions"].iloc[last_finite_idx])

        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: persistence on last finite admissions
            prediction = last_finite_value
        else:
            # Long-lag: prior-year seasonal
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)

            # Find closest finite historical row to prior_date
            date_diffs = (df["date"] - prior_ts).abs()
            # Only consider rows with finite admissions
            date_diffs[~finite_mask] = pd.Timedelta(days=10**6)
            idx_closest = date_diffs.idxmin()
            closest_date = df["date"].iloc[idx_closest]
            closest_value = float(df["admissions"].iloc[idx_closest])
            date_distance = abs((closest_date - prior_ts).days)

            if date_distance <= 21:
                prediction = closest_value
            else:
                # Fallback: mean of finite admissions in last min(4, n) rows
                last_k = min(4, n)
                tail = df["admissions"].iloc[-last_k:]
                tail_finite = tail[np.isfinite(tail.values)]
                if len(tail_finite) > 0:
                    prediction = float(tail_finite.mean())
                else:
                    prediction = 0.0

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0 and finite_mask.any():
            prediction = float(df["admissions"].loc[finite_mask].median())
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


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
