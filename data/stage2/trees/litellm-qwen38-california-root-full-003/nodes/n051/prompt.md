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

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "The year-over-year ratio of admissions at comparable seasonal points is relatively stable; scaling the seasonal anchor by the current-year ratio projects the current level onto the expected seasonal trajectory, capturing both magnitude and seasonal position.", "implementation_instructions": "1. Read task.json and history.csv. 2. Compute target_lag_days. 3. If target_lag_days <= 28 (short-lag) and len(df) >= 2: a) seasonal_anchor = target_end_date - timedelta(days=364); find the row in df with date closest to seasonal_anchor → S. b) prev_anchor = last_obs_date - timedelta(days=364); find the row in df with date closest to prev_anchor → S_prev. c) If S_prev > 0 and S is found: prediction = S * (last_admissions / S_prev). d) If S_prev <= 0 or S not found: prediction = last_admissions (persistence fallback). 4. If target_lag_days > 28 (long-lag): use parent's seasonal window logic. 5. If history is empty: prediction = 0.0. 6. Clamp to nonnegative and finite. Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback: zero denominator (S_prev=0) → persistence; no seasonal anchor row → persistence; empty history → 0.", "rationale": "The short_lag case has calendar_rows 2023-11-25=459 and 2023-11-11=231 (ratio≈1.99 for seasonal progression); the current-year ratio 142/231≈0.615 applied to the seasonal anchor 459 yields ≈282, reflecting that this year's flu is weaker but still rising toward a peak.", "title": "Seasonal ratio adjustment", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "prediction = 459 * (142/231) ≈ 282.2, using the seasonal ratio to project the current level onto the 52-week-ago anchor"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0457142857142. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag persistence for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = the last observed admissions
  value. This is the persistence baseline, which captures the current level without
  dilution from older, less relevant observations.
- If target_lag_days > 28 (long-lag): compute anchor = target_end_date - 364 days.
  Select all rows where |date - anchor| <= 14 days.
  - If 1 or more rows selected: prediction = mean of their admissions.
  - If 0 rows: fall back to nearest single row to anchor.
  - If fewer than 53 total rows: use day-of-year matching with ±10 day tolerance.
  - Final fallback: overall mean of admissions.
- Fallback: if history is empty, prediction = 0.0.

Applicability: For short-lag origins (last observation within 28 days of target),
the most recent value is the best predictor because it is only 1-4 weeks from the
target and captures the current level. For long-lag origins where the last
observation is far from the target, averaging a window around the seasonal anchor
reduces variance from a single noisy week.

Deviation from parent (n011): The short-lag branch now uses the single last
observed value instead of the mean of the last 4 values. The rationale is that
during the rising phase of the flu season, averaging with older (lower) values
dilutes the signal. The persistence baseline (ancestor n000) achieved MAE 525.77
vs. 781.02 for the parent, with the gap attributed to this dilution effect on
the 28 short-lag origins that dominate the score.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag between last observation and target
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: wider seasonal window around 52-week-ago anchor
            anchor = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Select rows within ±14 days of anchor
                date_diff_days = (df["date"] - anchor).dt.days.abs()
                mask = date_diff_days <= 14
                selected = df[mask]

                if len(selected) >= 1:
                    prediction = float(selected["admissions"].mean())
                else:
                    # No rows within ±14 days: fall back to nearest single row
                    closest_idx = date_diff_days.idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback for short history: day-of-year matching with ±10 day tolerance
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 10
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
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
