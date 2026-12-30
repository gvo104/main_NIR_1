# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n027. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d001", "hypothesis": "The prior-year target-period value alone is a more robust long-lag predictor than ratio-scaled scaling, because the end-of-season-to-prior-year ratio (last_obs / prior_year_same) is a noisy single-point estimate that does not reliably predict peak-season intensity ratios. Expected improvement on the 7 long-lag origins.", "implementation_instructions": "Read history.csv and task.json as before. Compute target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 28: use the last observation value (persistence). If target_lag_days > 28: find the nearest row to (target_end_date - 365 days) within 7 days and use its admissions value directly as the prediction. If no row is found within 7 days, fall back to the median of the last min(12, len(df)) rows. If history is empty, prediction = 0.0. Clip to nonnegative. No ratio computation is performed in the long-lag branch.", "rationale": "In the long_lag case, the parent computes 373 * (150/110) = 508, inflating the prior-year peak by 36% based on a single late-season comparison. The ratio assumes the current season's relative intensity at the end of the season matches its relative intensity at peak, which is not guaranteed. The prior-year target (373) directly encodes the seasonal peak magnitude without this uncertain adjustment.", "title": "Unscaled prior-year seasonal value for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "Prediction equals 373, the admissions value at 2023-11-18 (the prior-year target within 7 days of 2024-11-16 - 365 = 2023-11-16), without the ratio multiplier 150/110."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 593.8167965367966. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Linear trend extrapolation for short-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. Take the last min(6, len(df)) rows.
  2. If len >= 3, assign x = 0, 1, ..., n-1 and fit a linear OLS (numpy polyfit degree 1).
  3. Predict at x = n (one step beyond the last observation).
  4. Clip to nonnegative.
  5. Fallback: if fewer than 3 rows, use the last observation directly.

- If the gap exceeds 28 days (long lag):
  1. Find prior-year target value: nearest row to target_end_date - 365 within 7 days.
  2. Find prior-year same-period value: nearest row to last_obs_date - 365 within 7 days.
  3. If both exist and prior_year_same_period > 0:
     prediction = prior_year_target * (last_obs / prior_year_same_period)
  4. Fallback if prior_year_same_period is 0 or not found: use prior_year_target directly.
  5. If prior_year_target not found either: median of last 12 rows, else median of all.

Applicability: The linear trend captures momentum during surges or declines in the
short-lag case, where a flat mean of recent values would underpredict (or overpredict)
the next week. The long-lag branch uses seasonal ratio scaling to handle the large
calendar gaps common in influenza data where the last observation may lag the target
by up to 203 days.

Deviation from planner: None. The implementation follows the instructions exactly.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: linear trend extrapolation
            n = min(6, len(df))
            recent = df["admissions"].iloc[-n:].values.astype(float)

            if n >= 3:
                x = np.arange(n, dtype=float)
                # Fit linear OLS: y = slope * x + intercept
                coeffs = np.polyfit(x, recent, deg=1)
                slope, intercept = coeffs[0], coeffs[1]
                # Predict one step beyond the last observation
                prediction = slope * n + intercept
            else:
                # Fallback: fewer than 3 rows, use last observation
                prediction = last_obs
        else:
            # Long lag branch: seasonal ratio scaling
            # Step 1: Find prior-year target value
            anchor_target = target_end_date - timedelta(days=365)
            prior_year_target = find_nearest_value(df, anchor_target, max_days=7)

            if prior_year_target is not None:
                # Step 2: Find prior-year same-period value
                anchor_same = last_date - timedelta(days=365)
                prior_year_same = find_nearest_value(df, anchor_same, max_days=7)

                if prior_year_same is not None and prior_year_same > 0:
                    # Step 3: Scale by seasonal ratio
                    prediction = prior_year_target * (last_obs / prior_year_same)
                else:
                    # Step 4: Fallback - use prior_year_target directly
                    prediction = prior_year_target
            else:
                # Step 5: prior_year_target not found - median of last 12
                n = min(12, len(df))
                prediction = df["admissions"].iloc[-n:].median()

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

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
