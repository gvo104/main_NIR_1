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

sample_id: n041. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d001", "hypothesis": "During rising or falling influenza seasons, a linear trend fitted over the last 4-8 weeks captures the direction of travel and will be closer to the target than flat persistence. The 28 short-lag origins (14-day gap) benefit from trend adjustment when the season is accelerating or decelerating. Expected to reduce MAE on short-lag origins by tracking the slope of recent admissions.", "implementation_instructions": "1. Read task.json for target_end_date. Read history.csv, sort by date. 2. Compute target_lag_days = (target_end_date - last_observed_date).days. 3. If target_lag_days > 28: use parent's multi-year seasonal average (unchanged). 4. If target_lag_days <= 28: Let n_recent = min(8, len(history)). Take the last n_recent observations. Fit linear regression y = a + b*x where x = 0, 1, 2, ..., n_recent-1 (week index within the window). Compute weeks_ahead = (target_end_date - last_observed_date).days / 7. prediction = a + b*(n_recent - 1 + weeks_ahead). 5. Fallback: if n_recent < 4, use persistence (last observed value). If the fitted slope b is negative and prediction would go below 0, clip to 0. 6. Clip to nonnegative, ensure finite. Write to ./working/prediction.json.", "rationale": "In the short_lag fixed input, recent values show a clear upward trend (30, 30, 70, 130, 89, 142 over 6 weeks). Pure persistence gives 142, but the trend is clearly positive. Last year at the target date (2023-11-25) was 459, suggesting the season is still rising. A trend extrapolation would give a higher, more accurate forecast than the flat last value.", "title": "Linear trend extrapolation for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-02"], "expected": "Prediction should be greater than the last observed value of 142, reflecting the clear upward trend in the recent 6 weeks (30, 30, 70, 130, 89, 142). Expected branch: prediction > 142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 558.4777777777778. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal average for long-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = last observed admissions (persistence).
- If target_lag_days > 28: for k = 1, 2, 3, ..., compute anchor_date =
  target_end_date - 364*k days. Find all history rows whose date is within
  ±14 days of anchor_date. Collect all such admissions values across all k.
  Prediction = mean of all collected values.
  If no values found, fall back to overall mean of all history admissions.
- Forecast is clipped to nonnegative and checked for finiteness.

Deviation from parent: Instead of using only the single closest row to
target_end_date - 364 days (k=1), this implementation averages across
multiple years' observations near the target date. This reduces variance
from single-year anomalies, particularly useful for the 7 long-lag origins
where the last observation is 4-5 months stale. The hypothesis is that
averaging e.g. November 2022 and November 2023 values gives a more central
seasonal estimate than relying solely on the 2023 value, which may reflect
an atypically severe season.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observed value)
        prediction = float(y[-1])
    else:
        # Long lag: multi-year seasonal average
        collected_values = []
        first_date = dates[0]

        for k in range(1, 10):  # Up to 9 years back (safety bound)
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)

            # Stop if even the latest possible matching date is before
            # the first observation — no further k will yield matches
            if anchor_date + pd.Timedelta(days=14) < first_date:
                break

            # Find all rows within ±14 days of anchor_date
            date_diffs = np.abs((dates - anchor_date).days).values
            mask = date_diffs <= 14
            if mask.any():
                collected_values.extend(y[mask].tolist())

        if collected_values:
            prediction = float(np.mean(collected_values))
        else:
            prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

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
