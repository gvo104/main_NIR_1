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

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "Averaging the current-to-last-year level ratio over the last 3 weeks reduces noise in the ratio estimate compared to a single-week ratio, improving accuracy when individual weeks are at turning points or have small denominators. Expected to reduce MAE on short-lag origins where the single-week ratio is unstable.", "implementation_instructions": "Read history.csv and task.json as before. Compute lag_days; if >28 use the parent's long-lag branch unchanged. For the short-lag branch: (1) For each of the last 3 weeks in history (weeks t-1, t-2, t-3 by date), compute ref_i = week_date_i - 364 days and find the closest history row within ±14 days to get last_year_value_i. (2) For each pair where last_year_value_i > 0, compute ratio_i = current_value_i / last_year_value_i. (3) If at least 2 valid ratios exist, avg_ratio = mean(ratios). (4) Find seasonal_target = value closest to target_end_date - 364 days within ±14 days. (5) forecast = seasonal_target * avg_ratio. Fallbacks: if only 1 valid ratio, use that single ratio (reduces to parent's method). If 0 valid ratios or seasonal_target is None, use persistence (last_value). Clip to nonnegative and ensure finite.", "rationale": "In the short_lag case the last value is 55 and last year's same week is 88, giving ratio 0.625. The preceding weeks (15, 7) may have different ratios to their last-year counterparts, and a single noisy week (e.g., a zero or very small last-year value) can distort the parent's single-ratio estimate. Averaging over 3 weeks smooths this.", "title": "Multi-week level ratio for seasonal scaling", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast equals seasonal_target (178) multiplied by the mean of the available level ratios for these 3 weeks; if fewer than 2 valid ratio pairs exist, falls back to the parent's single-ratio or persistence."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.03985365764856. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal momentum for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 (short-lag branch):
  a) Compute ref_target = target_end_date - 364 days; find the history row
     closest to ref_target within ±14 days → seasonal_target.
  b) Compute ref_last = last_obs_date - 364 days; find the history row
     closest to ref_last within ±14 days → seasonal_last.
  c) If both found and seasonal_last > 0: growth = seasonal_target / seasonal_last;
     forecast = last_value * growth.
  d) Fallback: if either seasonal reference is missing or seasonal_last == 0,
     use persistence (last_value).
- If lag_days > 28 (long-lag branch): annual analogue logic (same as parent).
  ref_date = target_end_date - 364 days; closest row within ±14 days;
  fallback to month median, then overall median.

Rationale: In the short-lag case, influenza admissions often show seasonal
acceleration. Pure persistence underestimates the target when the season is
ramping. Scaling by last year's week-over-week growth at the same point in
the season captures this momentum. Example: last value 55, last year same
point 88→178, growth ≈ 2.02, forecast ≈ 111 (between persistence 55 and
seasonal target 178).

Applicability: 28 of 35 validation origins have a 14-day lag (short-lag
branch). The seasonal momentum correction is expected to improve MAE on
these origins where admissions are ramping and the raw last value
underestimates the target.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the admissions value of the row in df closest to target_date
    within tolerance_days. Returns None if no row is within tolerance."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = date_diffs[mask].idxmin()
        return float(df.loc[idx, "admissions"])
    return None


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
        # Short-lag branch: seasonal momentum
        last_value = float(df["admissions"].iloc[-1])

        # Find seasonal reference at target week (last year)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest(df, ref_target, tolerance_days=14)

        # Find seasonal reference at last-obs week (last year)
        ref_last = last_date - pd.Timedelta(days=364)
        seasonal_last = find_closest(df, ref_last, tolerance_days=14)

        if (
            seasonal_target is not None
            and seasonal_last is not None
            and seasonal_last > 0
        ):
            growth = seasonal_target / seasonal_last
            forecast = last_value * growth
        else:
            # Fallback: persistence
            forecast = last_value
    else:
        # Long-lag branch: annual analogue (same as parent)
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
