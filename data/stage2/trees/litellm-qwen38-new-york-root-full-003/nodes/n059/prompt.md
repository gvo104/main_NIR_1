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

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "Averaging the same-calendar-week value across all available years in history for the seasonal reference reduces year-to-year variance in the seasonal shape estimate. The ratio scaling still adjusts for current-year intensity, so a more stable shape reference improves accuracy without losing the intensity adaptation.", "implementation_instructions": "For short-lag origins (lag_days <= 28): (1) Compute ref_target = target_end_date - 364 days. (2) For n = 0, 1, 2, ...: compute candidate_date = ref_target - n*364 days. Find the row in history closest to candidate_date within ±14 days tolerance. Collect all found values. Stop when candidate_date is before the first date in history. (3) If >= 1 value found: seasonal_ref = mean of all found values. If 0 found: fallback to persistence (forecast = last_value). (4) Compute last_year_recent: find row closest to last_observed_date - 364 days within ±14 days. (5) If last_year_recent found and > 0: ratio = last_value / last_year_recent. If 0.1 <= ratio <= 3.0: forecast = seasonal_ref * ratio. Else: forecast = last_value. (6) If last_year_recent not found or = 0: forecast = seasonal_ref (use shape without intensity adjustment). (7) For long-lag origins: unchanged from parent. (8) Clip to [0, inf), ensure finite. Fallback: if no multi-year values found, seasonal_ref defaults to the single closest value (reduces to parent behavior).", "rationale": "The parent uses only k=1 (last year, 2023-11-25=178) as the seasonal reference. Ancestor n005 showed multi-year averaging was worse for long-lag (515 vs 350), but that was without ratio scaling. With ratio scaling handling intensity separately, a lower-variance shape estimate from multiple years should complement the ratio rather than conflict with it.", "title": "Multi-year seasonal reference with ratio scaling", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2024-11-09", "2023-11-11"], "expected": "The seasonal reference at 2023-11-25 is 178. With the fixed input, if only one year's value exists at that calendar week, the multi-year mean equals 178 (single-year fallback). The ratio is 55/88≈0.625, yielding forecast ≈178×0.625≈111, same as parent in this case."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 316.6691613055528. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-scaled seasonal reference for short-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Compute ref_target = target_end_date - 364 days. Find the row in history closest to ref_target within ±14 days; call its value seasonal_ref.
  2. Compute ref_recent = last_observed_date - 364 days. Find the row closest to ref_recent within ±14 days; call its value last_year_recent.
  3. If both found and last_year_recent > 0: ratio = last_value / last_year_recent. If 0.1 <= ratio <= 3.0: forecast = seasonal_ref * ratio. Else: forecast = last_value (persistence fallback).
  4. If either reference not found: forecast = last_value (persistence fallback).
- For long-lag origins (lag_days > 28): single-year seasonal reference with median fallback (same as parent).

Applicability: During the rising or falling phase of the influenza season, pure persistence underestimates or overestimates the next week. Scaling the same-week-last-year value by the ratio of the current recent observation to last year's value at the same calendar point captures year-to-year intensity while preserving seasonal shape.

Deviation from parent: The parent uses pure persistence for short-lag origins. This implementation adds a ratio-scaled seasonal reference that captures the seasonal trajectory while adjusting for year-to-year intensity differences.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the row in df closest to target_date within tolerance_days. Returns the admissions value or None."""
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
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short lag: ratio-scaled seasonal reference
        # Step 1: Find seasonal_ref (same week last year as target)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_ref = find_closest(df, ref_target, tolerance_days=14)

        # Step 2: Find last_year_recent (same week last year as last observation)
        ref_recent = last_observed_date - pd.Timedelta(days=364)
        last_year_recent = find_closest(df, ref_recent, tolerance_days=14)

        # Step 3 & 4: Apply ratio scaling or fallback
        if (
            seasonal_ref is not None
            and last_year_recent is not None
            and last_year_recent > 0
        ):
            ratio = last_value / last_year_recent
            if 0.1 <= ratio <= 3.0:
                forecast = seasonal_ref * ratio
            else:
                forecast = last_value  # persistence fallback
        else:
            forecast = last_value  # persistence fallback
    else:
        # Long lag: single-year seasonal reference (k=1)
        ref = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback: overall median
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
