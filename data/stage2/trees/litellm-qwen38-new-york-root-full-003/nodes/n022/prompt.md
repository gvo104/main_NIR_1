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

sample_id: n022. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d000", "hypothesis": "The last observed value (persistence) captures current level but discards the expected seasonal acceleration. Scaling it by last year's week-over-week growth rate at this point in the season projects the trajectory forward. Expected to reduce MAE on the 28 short-lag origins where admissions are ramping (e.g., 15→55 in the check case) and the raw last value underestimates the target.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28 (short-lag branch): a) Compute ref_target = target_end_date - 364 days; find the history row closest to ref_target within ±14 days → seasonal_target. b) Compute ref_last = last_obs_date - 364 days; find the history row closest to ref_last within ±14 days → seasonal_last. c) If both found and seasonal_last > 0: growth = seasonal_target / seasonal_last; forecast = last_value * growth. d) Fallback: if either seasonal reference is missing or seasonal_last == 0, use persistence (last_value). 4. If lag_days > 28 (long-lag branch): keep the parent's annual analogue logic unchanged (ref_date = target_end_date - 364 days, closest row within ±14 days, fallback to month median, then overall median). 5. Clip to [0, inf], ensure finite, write to ./working/prediction.json.", "rationale": "In the short_lag case, the last 6 weeks show 7→0→5→7→15→55, a clear upward trend. The seasonal reference at the target week (2023-11-25) is 178 while the seasonal reference at the last-obs week (2023-11-11) is 88, giving a growth factor of ~2.0. Pure persistence (55) likely underestimates the target; the seasonal momentum forecast (~111) better reflects the expected acceleration.", "title": "Seasonal momentum for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "forecast ≈ 55 × (178/88) ≈ 111, which is strictly between the persistence value (55) and the seasonal target (178)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Persistence for short-lag branch, annual analogue for long-lag branch.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: use the last observed value (persistence). Rationale:
  influenza admissions trend sharply week-to-week, so a 3-week mean dilutes
  the current trajectory. The persistence baseline (MAE 370.46) outperforms
  the parent hybrid (MAE 503.91) because 28 of 35 origins have a 14-day lag
  where the last value is a stronger predictor than the mean of the last 3.
- If lag_days > 28: use the annual analogue logic from the parent.
  ref_date = target_end_date - 364 days; find the row closest to ref_date
  within ±14 days; fallback to median of rows in same calendar month/year as
  ref_date; if still none, overall median.

Applicability: This direction corrects the parent's regression on short-lag
origins by replacing the 3-week mean with the single most recent observation,
while preserving the seasonal analogue for longer lags where recent data is
from a different season.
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

    # Compute lag between last observation and target
    last_date = df["date"].max()
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: persistence (last observed value)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: annual analogue (same week last year, 364 days = 52 weeks)
        ref_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback 1: median of rows in same calendar month and year as ref_date
            ref_month = ref_date.month
            ref_year = ref_date.year
            month_mask = (df["date"].dt.month == ref_month) & (
                df["date"].dt.year == ref_year
            )
            if month_mask.any():
                forecast = float(df.loc[month_mask, "admissions"].median())
            else:
                # Fallback 2: overall median of history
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
