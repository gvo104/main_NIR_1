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

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "When target_lag_days <= 28 and the last three released weeks are strictly increasing, the target week is in a rising phase, so a least-squares slope over the last three weeks should beat pure persistence; otherwise keep persistence to protect flat/descending origins. Expected effect: less under-forecasting on rising pre-season origins while preserving the parent's strong short-lag behavior elsewhere.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If history is empty, write 0. Compute last_date and target_lag_days=(target_end_date-last_date).days. If target_lag_days > 28, use the parent long-lag 52-week analogue unchanged. If <=28, base=last admissions. Take the last 3 rows. If there are at least 3, admissions are strictly increasing, and the date span >0, fit a least-squares slope per day over those 3 points. If slope > 0, raw=base+slope*target_lag_days. Let S be the admissions value closest to target_end_date-364 within 14 days, if available. cap=max(base,S) when S exists; otherwise cap=base+3*(max(last3)-min(last3)). If cap<base, cap=base. prediction=min(raw,cap). Fallback to base if fewer than 3 rows, not strictly increasing, span<=0, slope<=0, target_lag_days<=0, or any value is nonfinite. Clip to finite nonnegative.", "rationale": "short_lag recent_rows contain 2024-10-26=12, 2024-11-02=27, and 2024-11-09=34, a monotone rise that the parent's persistence branch discards.", "title": "Rising-trend short-lag extrapolation", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Strict-rise short-lag branch triggers on 12,27,34 and the forecast is >34."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 265.0857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
52-week single-year seasonal analogue for long-lag origins in weekly Illinois
influenza hospital admissions forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28: use persistence (last observed value).
    Rationale: when the last observation is very recent, the current level
    is a much better predictor than a year-ago value.
  - If target_lag_days > 28: single-year 52-week seasonal analogue.
    1. Compute anchor = target_end_date - 364 days (exact 52-week offset,
       aligning to the Saturday weekly grid).
    2. Find the observation in history with the smallest absolute date
       difference to anchor.
    3. If the closest observation is within 7 days of anchor, use its value
       directly.
    4. If no observation within 7 days, expand search to 14 days and use
       the closest.
    5. If still no observation within 14 days, fall back to the median of
       all observations in the same calendar month as target_end_date.
    6. If history is empty, prediction = 0.

Rationale for deviation from parent:
  The parent averaged across k=1,2,3 years (±14-day windows), which mixes
  values from years with different peak timing and intensity, diluting the
  seasonal signal. Using the single closest observation at exactly 364 days
  (52 weeks) prior is a more precise seasonal match on the weekly grid,
  recovering the level seen in n004 (MAE 265.09) vs parent's 275.18.

Applicability:
  - Short-lag origins (lag ≤ 28 days): persistence captures the current level.
  - Long-lag origins (lag > 28 days): single-year 52-week analogue.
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
            # Persistence: use last observed value
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: single-year 52-week seasonal analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            # Step 3: check if any observation within 7 days
            within_7 = date_diffs <= pd.Timedelta(days=7)
            if within_7.any():
                # Use the closest observation within 7 days
                idx = date_diffs[within_7].idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                # Step 4: expand to 14 days
                within_14 = date_diffs <= pd.Timedelta(days=14)
                if within_14.any():
                    # Use the closest observation within 14 days
                    idx = date_diffs[within_14].idxmin()
                    prediction = float(df.loc[idx, "admissions"])
                else:
                    # Step 5: fallback to same calendar month median
                    target_month = target_end_date.month
                    mask = df["date"].dt.month == target_month
                    if mask.sum() > 0:
                        prediction = float(df.loc[mask, "admissions"].median())
                    else:
                        # Final fallback: overall median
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
