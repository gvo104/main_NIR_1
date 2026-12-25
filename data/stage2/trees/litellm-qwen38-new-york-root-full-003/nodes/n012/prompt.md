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

sample_id: n012. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d000", "hypothesis": "For short-lag origins (lag ≤ 28 days), the last observed value is a better point forecast than the mean of the last 3 values because influenza admissions change rapidly during season onset and decline, and the most recent observation captures the current trajectory. Expected effect: reduces MAE on the 28 short-lag origins that dominate the score, moving overall MAE below the current 515.1 toward or below the persistence baseline of 370.457.", "implementation_instructions": "Read task.json and history.csv as before. Compute lag_days = (target_end_date - last_date).days. If lag_days <= 28: forecast = last row's admissions value (persistence). If lag_days > 28: retain the parent's multi-year seasonal average logic (iterate k=1..10, find closest row within ±14 days of target_end_date - 364k, mean of found values, fallback to median). Clip to nonnegative, ensure finite, write to ./working/prediction.json. No new inputs required beyond the existing history.csv and task.json.", "rationale": "The persistence baseline (n000) achieves MAE 370.457 while the parent (n005) achieves 515.1. Since 28 of 35 origins are short-lag, the parent's mean-of-last-3 strategy on these origins is the primary source of degradation relative to n000. The short_lag fixed input shows values 7, 0, 5, 7, 15, 55 — a clear upward trend where the last value (55) is far from the 3-point mean (25.67), illustrating how averaging lags the signal during rapid change.", "title": "Persistence for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast equals 55 (the last observed value on 2024-11-09), not the mean of last 3 which would be (15+55+7)/3 ≈ 25.67."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 515.1. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal average for long-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): forecast = mean of last 3 rows.
- For long-lag origins (lag_days > 28): for k = 1, 2, 3, ..., compute
  ref_k = target_end_date - 364*k days. For each ref_k, find the row in
  history closest to ref_k within ±14 days. Collect all found admission
  values and take their mean. If no values found, fall back to overall
  median of history.

Applicability: For long-lag origins where the most recent observation is
far from the target date, averaging the same calendar-week value across
all available years reduces variance from year-to-year fluctuation and
provides a more stable seasonal baseline than a single-year analogue.

Deviation from parent: The parent uses only k=1 (single-year analogue).
This extends to multiple years (k=1, 2, 3, ...) to smooth season-to-season
variation, which is particularly beneficial when the 2023-24 season was
anomalously strong relative to 2022-23.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag in days
    lag_days = (target_end_date - df["date"].max()).days

    if lag_days <= 28:
        # Short lag: mean of last 3 rows
        n = min(3, len(df))
        forecast = float(df["admissions"].tail(n).mean())
    else:
        # Long lag: multi-year seasonal average
        values = []
        min_date = df["date"].min()

        k = 1
        while k <= 10:
            ref_k = target_end_date - pd.Timedelta(days=364 * k)

            # If ref_k is more than 14 days before the earliest date, stop
            if (min_date - ref_k).days > 14:
                break

            # Find closest date within ±14 days
            date_diffs = (df["date"] - ref_k).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
                idx = date_diffs[mask].idxmin()
                values.append(float(df.loc[idx, "admissions"]))

            k += 1

        if values:
            forecast = float(np.mean(values))
        else:
            forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
