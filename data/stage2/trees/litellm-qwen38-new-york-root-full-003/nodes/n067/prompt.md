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

sample_id: n067. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d001", "hypothesis": "At 161-203 day horizons, the closest same-week seasonal analogue from the most recent prior year is the most informative seasonal signal. Using the first found analogue in order 364, 728, 1092 should reduce drift from older seasons and lower MAE on the seven long-lag origins.", "implementation_instructions": "Modify only the gap_days > 60 branch. For target_end_date, examine offsets 364, 728, and 1092 days earlier in that order. For each offset, find the nearest history observation within 14 days, with ties resolved by earliest date. Use the first found value as the forecast. If no seasonal analogue is found, forecast is the mean of the last min(3, len(history)) admissions, or 0 if history is empty. Preserve the short and medium branches from the parent. Clip to nonnegative and replace nonfinite values with 0.", "rationale": "n015's equal-weight multi-year long-lag average increased MAE from 334.04 to 345.23, and the long_lag case has a 203-day gap with a released 364-day analogue 2023-11-18=123.", "title": "Most-Recent Long-Lag Seasonal Analogue", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "gap_days=203 selects the long-lag branch; the 364-day analogue date 2023-11-18 is found with admissions 123, so the first-found analogue rule gives forecast=123."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 434.9058037763619. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-Week Level Ratio for Short Lag forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days):
  a) Compute seasonal_target_date = target_end_date - 364 days. Find seasonal_target_value via nearest observation within 14-day tolerance.
  b) For each of the last K=4 weeks in the history (most recent first), compute last_year_date = this_week_date - 364 days. Find the nearest observation to last_year_date within 14-day tolerance. If both this_week_value and last_year_value exist and last_year_value > 0, record ratio_i = this_week_value / last_year_value.
  c) If at least 2 valid ratios are found and seasonal_target_value is available: forecast = seasonal_target_value * median(ratios).
  d) If fewer than 2 valid ratios but seasonal_target_value and seasonal_last_value (at last_obs_date - 364) are available and seasonal_last_value > 0: fall back to parent's single-point ratio: forecast = last_obs * (seasonal_target_value / seasonal_last_value).
  e) If no seasonal data at all: forecast = last_obs.
- Medium lag (22-60 days): parent's logic unchanged (mean of last 3 * seasonal ratio).
- Long lag (> 60 days): parent's multi-year seasonal average logic unchanged.
- All forecasts clipped to nonnegative and checked for finiteness.

Applicability: The multi-week median ratio for short lag reduces noise compared to a
single-point ratio, especially when individual weeks are near zero or the epidemic
is in a rapidly changing phase. The medium and long lag branches are preserved from
the validated parent.

Deviation from parent: The parent used a single-point ratio (last_obs * seasonal_target /
seasonal_last) for short lag. This implementation computes per-week ratios for the last 4
weeks and uses the median, which is more robust to noisy or near-zero individual weeks.
"""

import json
import os
import pandas as pd
import numpy as np


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    idx = diffs.idxmin()
    return float(df["admissions"].iloc[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for zero observations
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days > 60:
        # Multi-year seasonal average for long lag (parent logic unchanged)
        values = []
        for offset in [364, 728, 1092]:
            seasonal_date = target_end_date - pd.Timedelta(days=offset)
            val = find_seasonal_analogue(df, seasonal_date)
            if val is not None:
                values.append(val)
        if len(values) > 0:
            forecast = float(np.mean(values))
        else:
            n = min(3, len(df))
            forecast = float(df["admissions"].iloc[-n:].mean())
    elif gap_days <= 21:
        # Short lag: Multi-week level ratio
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_target_value = find_seasonal_analogue(df, seasonal_target_date)

        # Compute per-week ratios for last K=4 weeks (most recent first)
        K = 4
        n_weeks = min(K, len(df))
        ratios = []

        for i in range(n_weeks):
            week_idx = len(df) - 1 - i
            this_week_date = df["date"].iloc[week_idx]
            this_week_value = float(df["admissions"].iloc[week_idx])
            last_year_date = this_week_date - pd.Timedelta(days=364)
            last_year_value = find_seasonal_analogue(df, last_year_date)

            if last_year_value is not None and last_year_value > 0:
                ratios.append(this_week_value / last_year_value)

        if len(ratios) >= 2 and seasonal_target_value is not None:
            forecast = seasonal_target_value * float(np.median(ratios))
        else:
            # Fallback: parent's single-point ratio
            seasonal_last_date = last_date - pd.Timedelta(days=364)
            seasonal_last_value = find_seasonal_analogue(df, seasonal_last_date)

            seasonal_usable = (
                seasonal_target_value is not None
                and seasonal_last_value is not None
                and seasonal_last_value > 0
            )

            last_obs = float(df["admissions"].iloc[-1])
            if seasonal_usable:
                ratio = seasonal_target_value / seasonal_last_value
                forecast = last_obs * ratio
            else:
                forecast = last_obs
    else:
        # Medium lag (22-60 days): parent logic unchanged
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_last_date = last_date - pd.Timedelta(days=364)

        seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
        seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

        seasonal_usable = (
            seasonal_analogue_target is not None
            and seasonal_analogue_last is not None
            and seasonal_analogue_last > 0
        )

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            forecast = recent_mean * ratio
        else:
            forecast = recent_mean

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
