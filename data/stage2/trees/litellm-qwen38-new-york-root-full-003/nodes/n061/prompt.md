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

sample_id: n061. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d001", "hypothesis": "Pure persistence ignores the typical week-over-week acceleration of flu admissions in November. The ratio of last year's target-week value to last year's value two weeks prior captures the expected growth rate. Multiplying the current last observation by this ratio adjusts for seasonal acceleration that persistence misses, improving accuracy on the 28 short-lag origins.", "implementation_instructions": "Read task.json and history.csv. Compute lag_days. If lag_days ≤ 28: (1) Compute ref = target_end_date − 364 days. (2) Find row closest to ref within ±14 days → seasonal_target. (3) Find row closest to ref − 14 days within ±14 days → seasonal_prior. (4) If both found and seasonal_prior > 0: ratio = seasonal_target / seasonal_prior; forecast = last_obs × ratio. (5) If seasonal_prior is 0 or either row missing: fallback to persistence (last_obs). If lag_days > 28: use single-point seasonal lookup (closest row to target−364 within 28 days; fallback median). Clip to ≥ 0, ensure finite. Write to ./working/prediction.json.", "rationale": "In the short_lag case, last year admissions rose from 88 (2023-11-11) to 178 (2023-11-25), a 2.02× increase over two weeks. The current last observation is 55 (2024-11-09). Persistence (55) likely under-predicts if similar acceleration is occurring, while the ratio-adjusted value (≈111) captures the expected seasonal ramp.", "title": "Seasonal acceleration ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "forecast equals 55 × (178/88) ≈ 111.25, computed as last_obs(55) × ratio of seasonal_target(178 at 2023-11-25) to seasonal_prior(88 at 2023-11-11)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 351.1543020931908. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Weighted multi-week seasonal reference for long-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): forecast = last row's admissions (persistence).
- For long-lag origins (lag_days > 28):
  1. Compute ref = target_end_date - 364 days (same calendar week last year).
  2. Select all rows in history with |date - ref| <= 21 days.
  3. If no rows found: forecast = median of all admissions (fallback).
  4. If exactly one row: forecast = that row's admissions (matches parent behavior).
  5. If multiple rows: compute weights w_i = exp(-|date_i - ref| / 7) for each row.
     forecast = sum(w_i * admissions_i) / sum(w_i).

Applicability: For long-lag origins where the most recent observation is far from
the target date, the same-calendar-week value from the most recent year is the
best available proxy. Averaging all available weeks within a ±21-day window of
the reference date, weighted by exponential decay of distance, reduces variance
from week-to-week random fluctuation while staying within the same season.
When only one week is available (as in the control case), the result equals
the parent's single-point lookup, confirming the fallback is safe.

Deviation from parent: The parent selects only the single closest row within
±14 days. This direction expands the window to ±21 days and uses exponential
decay weighting when multiple qualifying rows exist, reducing variance without
introducing bias from distant weeks.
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
        # Short lag: persistence (last row's admissions)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long lag: weighted multi-week seasonal reference
        ref = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±21 days of ref
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=21)
        selected = df[mask]

        if len(selected) == 0:
            # Fallback: overall median
            forecast = float(df["admissions"].median())
        elif len(selected) == 1:
            # Single row: use its value directly (matches parent behavior)
            forecast = float(selected["admissions"].iloc[0])
        else:
            # Multiple rows: exponential decay weighted average
            distances = (selected["date"] - ref).abs().dt.total_seconds() / 86400.0
            weights = np.exp(-distances / 7.0)
            forecast = float(
                np.sum(weights * selected["admissions"].values) / np.sum(weights)
            )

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
