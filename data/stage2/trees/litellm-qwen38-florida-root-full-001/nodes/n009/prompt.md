# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "The parent's single-week ratio is noisy. Using the median of 4-8 week-over-year ratios reduces variance. Using a window average (±3 weeks) for the seasonal target instead of a single point further reduces noise. This should improve the seasonal ratio's accuracy when the year-over-year intensity signal is genuine.", "implementation_instructions": "Read history.csv and task.json. Compute last_obs_date and target_end_date. (1) Compute seasonal window: find all rows within ±21 days of (target_end_date - 364d); if any exist, seasonal_target = mean of their admissions; else seasonal_target = None. (2) Compute ratio pairs: for each of the last min(8, len(df)) rows, find the row closest to (row.date - 364d) within 14 days; if found and its value > 0, compute ratio_i = row.admissions / counterpart.admissions. (3) If at least 3 valid ratio pairs: ratio = median(ratio_pairs), capped to [0.3, 3.0]. If fewer than 3: ratio = 1.0. (4) If seasonal_target is None: forecast = last_obs_val. Else: forecast = seasonal_target * ratio. Ensure finite and nonnegative. Fallback: zero denominators guard (skip pair if counterpart is 0); if no seasonal window rows, use persistence.", "rationale": "In the long_lag case, 2024-04-27 (266) vs 2023-04-29 (137) gives ratio ~1.94. Other recent weeks (428, 404, 314, 328, 243) are all substantially above their likely 2023 counterparts, suggesting a genuine intensity increase. The parent uses only the last single pair; the median of multiple pairs is more stable. The seasonal target 2023-11-18 (652) is a single point; a window average around it is more robust.", "title": "Robust multi-week median ratio with seasonal window average", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "Median ratio from multiple April pairs exceeds 1 (e.g., 266/137≈1.94); forecast = median_ratio * window_avg(around 2023-11-18, value 652), so forecast > 652"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 437.5027941426551. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.

Mechanism:
  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions
     (last_year_same_period = row closest to last_obs.date - 364 days)
  2. Cap ratio to [0.3, 3.0]
  3. forecast = last_year_target.admissions * ratio
     (last_year_target = row closest to target_end_date - 364 days)

Fallback: if last_year_same or last_year_target is not found within 21 days,
use the pure annual analogue (last_year_target value, i.e. ratio=1).
If last_year_target itself is unavailable, fall back to the last observation.

Applicability: Both short-lag (14-day gap) and long-lag (up to 203-day gap)
origins. In long-lag, the ratio captures overall season intensity from the
most recent available peak/shoulder data.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 3: Find last_year_same = row closest to (last_obs.date - 364d)
    last_year_same_target = last_obs_date - pd.Timedelta(days=364)
    date_diffs_s = (df["date"] - last_year_same_target).abs()
    idx_s = date_diffs_s.idxmin()
    last_year_same_date = df.loc[idx_s, "date"]
    last_year_same_val = float(df.loc[idx_s, "admissions"])
    last_year_same_gap = int(date_diffs_s.min().days)

    # Step 6: Find last_year_target = row closest to (target_end_date - 364d)
    last_year_target_target = target_end_date - pd.Timedelta(days=364)
    date_diffs_t = (df["date"] - last_year_target_target).abs()
    idx_t = date_diffs_t.idxmin()
    last_year_target_date = df.loc[idx_t, "date"]
    last_year_target_val = float(df.loc[idx_t, "admissions"])
    last_year_target_gap = int(date_diffs_t.min().days)

    # Determine ratio with fallback logic
    if last_year_same_gap > 21 or last_year_target_gap > 21:
        # Fallback: pure annual analogue (ratio = 1)
        ratio = 1.0
    else:
        # Step 4: Compute ratio with zero guard
        if last_year_same_val == 0:
            ratio = 1.0
        else:
            ratio = last_obs_val / last_year_same_val

        # Step 5: Cap ratio to [0.3, 3.0]
        ratio = max(0.3, min(3.0, ratio))

    # Step 7: Compute forecast
    if last_year_target_gap > 21:
        # Extreme fallback: use last observation
        forecast = last_obs_val
    else:
        forecast = last_year_target_val * ratio

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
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
