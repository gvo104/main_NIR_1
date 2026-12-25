# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n086. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d000", "hypothesis": "Averaging the current/last-year ratio over the last 2-3 weeks instead of using only the most recent single-week ratio reduces noise from individual weekly fluctuations. Since 28 of 35 origins are short-lag, this should reduce MAE on the dominant subset.", "implementation_instructions": "For short-lag origins (weeks_ahead <= 4): (1) For each of the last min(3, n) observations, compute the corresponding last-year date (obs_date - 364 days). (2) Find the history row closest to that last-year date; if within 14 days, record the ratio obs_admissions / lastyear_admissions (exclude if lastyear_admissions == 0). (3) Compute the mean of all valid ratios. (4) prediction = S_target * mean_ratio. Fallbacks: if fewer than 1 valid ratio, fall back to S_target. If S_target not within 21 days, use median of all admissions. For long-lag origins, retain parent logic unchanged (pure seasonal naive S_target). Clamp to >= 0.", "rationale": "The parent uses a single-point ratio (last_admissions / S_recent). In the short_lag case, the last 3 observations are 7, 15, 55 — a rapidly rising series. A single-week ratio of 55/88=0.625 may overstate the ratio if the prior weeks had lower ratios, or understate it. Averaging over 2-3 weeks provides a more stable intensity estimate.", "title": "Multi-week averaged YoY ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction = 178 * mean(valid ratios for last 3 weeks). Since 2023-11-11=88 is available, at least one ratio (55/88=0.625) is computed. The multi-week average will differ from the parent's single-ratio prediction of 111.25, reflecting the lower earlier-week ratios."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.0398536576485. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Pure seasonal naive for long-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Retain the parent's full YoY ratio
  logic. Scale last year's target-week value by the ratio of this year's latest
  observation to last year's same-week value.
  prediction = S_target * (last_admissions / S_recent)
  where S_target = admissions of row closest to (target_end_date - 364 days)
        S_recent  = admissions of row closest to (last_date - 364 days)
        last_admissions = admissions of the most recent observation.

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive (S_target)
  without any ratio computation.
  prediction = S_target
  where S_target = admissions of row closest to (target_end_date - 364 days).

  Rationale: The damped YoY ratio for long-lag origins compares a peak-phase
  observation (e.g., 163 in late April) to an onset-phase observation from a
  year earlier (e.g., 37 in late April prior year), producing a spurious
  intensity ratio (~4.4) that over-scales the seasonal naive baseline.
  Reverting to pure seasonal naive removes this phase mismatch.

Fallbacks:
- Empty history: prediction = 0.
- Long-lag: if no row is within 21 days of target_end_date - 364, use the
  median of all admissions in the history.
- Short-lag: if S_recent == 0 or missing, fall back to pure seasonal naive (S_target).
- Prediction clamped to >= 0.

Applicability: Most useful when the current flu season intensity differs
significantly from last year and the forecast origin is far from the target
(long lag means we're forecasting well past the last available observation).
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_admissions = float(df["admissions"].iloc[-1])
        weeks_ahead = (target_end_date - last_date).days / 7.0

        # S_target: admissions of row closest to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_target = (df["date"] - target_last_year).abs()
        idx_target = diffs_target.idxmin()
        S_target = float(df["admissions"].iloc[idx_target])
        min_diff_target = diffs_target.iloc[idx_target]

        if weeks_ahead > 4:
            # Long-lag: pure seasonal naive
            if min_diff_target <= pd.Timedelta(days=21):
                prediction = S_target
            else:
                # Fallback: median of all admissions
                prediction = float(df["admissions"].median())
        else:
            # Short-lag: full YoY ratio
            recent_last_year = last_date - pd.Timedelta(days=364)
            diffs_recent = (df["date"] - recent_last_year).abs()
            idx_recent = diffs_recent.idxmin()
            S_recent = float(df["admissions"].iloc[idx_recent])

            if S_recent > 0:
                prediction = S_target * (last_admissions / S_recent)
            else:
                # Fallback: pure seasonal naive
                prediction = S_target

    # Clamp to nonnegative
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
