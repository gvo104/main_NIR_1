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

sample_id: n040. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d000", "hypothesis": "The harmonic model (annual sinusoidal fit) captures the seasonal shape and can extrapolate to any target date. For long-lag origins (161-203 days stale), the fitted seasonal cycle should predict November peak values far more accurately than the multi-year seasonal average, as evidenced by n008's MAE of 516.03 vs the parent's 558.48. Expected to reduce MAE on the 7 long-lag origins by replacing the noisy multi-year lookup with a smooth parametric seasonal curve.", "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv, sort by date. 2. Compute target_lag_days = (target_end_date - last_observed_date).days. 3. If target_lag_days <= 28: prediction = last observed value (persistence, same as parent). 4. If target_lag_days > 28: Fit harmonic regression y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52) where t = (date - first_date).days / 7 (week index from first observation). Use numpy lstsq on design matrix [1, t, sin, cos]. 5. Compute target_t = (target_end_date - first_date).days / 7. 6. prediction = b0 + b1*target_t + b2*sin(2*pi*target_t/52) + b3*cos(2*pi*target_t/52). 7. Fallback: if n < 104 (less than 2 full years) or lstsq fails, fall back to parent's multi-year seasonal average (anchor at target_end_date - 364*k, collect within ±14 days, mean). 8. Clip to nonnegative, ensure finite. Write to ./working/prediction.json.", "rationale": "n008 (persistence for short-lag + harmonic for long-lag) achieved MAE 516.03, outperforming the parent n019 (persistence + multi-year seasonal average) at 558.48. The harmonic model's advantage is that it uses all historical data to fit a smooth seasonal curve rather than relying on a narrow ±14-day window that may capture atypical weeks or include too many years' noise.", "title": "Harmonic regression for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29"], "expected": "Prediction should be substantially above the last observed value of 151 (April), reflecting the November seasonal peak. Expected branch: prediction > 200, consistent with the 2023-11-18 value of 360 in the calendar rows."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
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
