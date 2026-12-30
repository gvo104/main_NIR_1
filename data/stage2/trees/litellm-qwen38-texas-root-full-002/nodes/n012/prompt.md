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

sample_id: n012. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d000", "hypothesis": "When admissions are in a strong surge or decline (as in the short_lag case where values rise from 2 to 182 over 6 weeks), a flat mean of the last 3 weeks underpredicts the next week. A linear trend extrapolation captures the direction and magnitude of change, reducing MAE on the 28 short-lag origins where recent momentum is informative.", "implementation_instructions": "Replace the short-lag branch (target_lag_days <= 28) as follows: 1) Take the last min(6, len(df)) rows. 2) If len >= 3, assign x = 0, 1, ..., n-1 to these rows and fit OLS (numpy polyfit degree 1 or manual slope/intercept). 3) Predict at x = n (one step beyond the last observation). 4) Clip to nonnegative. 5) Fallback: if fewer than 3 rows, use the last observation directly. 6) If the slope is negative and the predicted value would be negative, clip to 0. Required inputs: history.csv (date, admissions columns), task.json (target_end_date). No new dependencies beyond numpy/pandas already available.", "rationale": "The short_lag fixed input shows a clear upward surge: 2, 79, 46, 63, 95, 182 over the last 6 weeks. The mean of last 3 is 113.33, but the last observation alone is 182 and a linear fit on the last 4 points (46, 63, 95, 182) extrapolates to approximately 206, suggesting the flat mean discards the slope information that is most predictive during rapid transitions.", "title": "Linear trend extrapolation for short-lag branch", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The trend-based prediction should exceed 113.33 (the mean of last 3: 63, 95, 182) because the recent slope is strongly positive; specifically it should be above 150 given the last 4-point linear extrapolation yields approximately 206."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 704.4987012987012. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal ratio scaling for long-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation,
  forecast the mean of the last 3 weeks' admissions (captures recent level/trend).
- If the gap exceeds 28 days (long lag):
  1. Find prior-year target value: nearest row to target_end_date - 365 within 7 days.
  2. Find prior-year same-period value: nearest row to last_obs_date - 365 within 7 days.
  3. If both exist and prior_year_same_period > 0:
     prediction = prior_year_target * (last_obs / prior_year_same_period)
  4. Fallback if prior_year_same_period is 0 or not found: use prior_year_target directly.
  5. If prior_year_target not found either: median of last 12 rows, else median of all.
- Output is clipped to nonnegative.

Applicability: For short lags, uses recent persistence. For long lags,
scales the prior-year target-period value by the ratio of the current last
observation to the prior-year same-period value, accounting for inter-seasonal
intensity differences. This improves on the parent's flat prior-year value by
capturing whether the current season is running stronger or weaker than the
prior year at the same seasonal point.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns (value) or None if no row is within max_days.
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
            # Short lag: mean of last 3 admissions
            n = min(3, len(df))
            prediction = df["admissions"].iloc[-n:].mean()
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
