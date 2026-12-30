# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n024. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d000", "hypothesis": "The parent's short-lag multiplicative ratio can be overconfident when the prior-year denominator is small. Shrinking the ratio toward 1 should reduce MAE on the 28 one-week origins, especially in low-baseline ramp weeks, while still allowing a larger adjustment when the prior-year same-week value is substantial.", "implementation_instructions": "Read task.json and history.csv. Compute lag_days from last observation to target_end_date. If lag_days > 28, keep the parent's annual-analogue long-lag branch. If lag_days <= 28, set persistence=last admissions. Compute seasonal_target as the available observation closest to target_end_date-364d within +/-14d and seasonal_last as the closest to last_observed_date-364d within +/-14d; break ties by earlier date. If either is missing or seasonal_last == 0, forecast=persistence. Otherwise ratio=seasonal_target/seasonal_last. Compute dist_t and dist_l in days to the anchors, proximity=max(0.01, 1-min(dist_t,dist_l)/14), trust=seasonal_last/(seasonal_last+50)*proximity, multiplier=1+trust*(ratio-1), and forecast=persistence*multiplier. Clamp to max(0,forecast). If history is empty, forecast=0.0. Always write a finite nonnegative JSON prediction.", "rationale": "Parent MAE 283.61 is worse than n004's 265.09, and fixed short_lag has 2024-11-09=34, 2023-11-25=102, and 2023-11-11=54, so the unshrunken ratio forecast is 64.22, a large multiplier that may be noisy.", "title": "Shrink short-lag seasonal ratio toward persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Short-lag branch runs; with 34, 102, and 54 the shrunk forecast is finite and strictly between 34 and 64.22."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 283.61159249969654. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal ratio adjustment for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch):
  - Use multiplicative seasonal ratio adjustment:
    forecast = last_value * (seasonal_target / seasonal_last)
  - seasonal_target: observation closest to (target_end_date - 364 days) within ±14 days
  - seasonal_last: observation closest to (last_observed_date - 364 days) within ±14 days
  - This adjusts persistence for where we are in the seasonal cycle, capturing
    seasonal acceleration/deceleration patterns.
  - Fallback to persistence (last_value) if either seasonal lookup fails or seasonal_last == 0.
- If lag_days > 28 (long-lag branch): use annual analogue logic (same as parent).

Annual analogue fallbacks:
  1. Closest observation within ±7 days of anchor.
  2. Closest observation within ±14 days of anchor.
  3. Median of observations in the same calendar month of the prior year.
  4. Overall median of available history.

Clamp to max(0, forecast). Fallback: if history is empty, forecast = 0.0.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: seasonal ratio adjustment
            # Find seasonal_target: closest observation to (target_end_date - 364 days)
            anchor_target = target_end_date - pd.Timedelta(days=364)
            date_diffs_target = (df["date"] - anchor_target).abs()
            mask_target = date_diffs_target <= pd.Timedelta(days=14)

            # Find seasonal_last: closest observation to (last_observed_date - 364 days)
            anchor_last = last_observed_date - pd.Timedelta(days=364)
            date_diffs_last = (df["date"] - anchor_last).abs()
            mask_last = date_diffs_last <= pd.Timedelta(days=14)

            if mask_target.any() and mask_last.any():
                candidates_target = df[mask_target]
                closest_target_idx = (
                    (candidates_target["date"] - anchor_target).abs().idxmin()
                )
                seasonal_target = float(df.loc[closest_target_idx, "admissions"])

                candidates_last = df[mask_last]
                closest_last_idx = (
                    (candidates_last["date"] - anchor_last).abs().idxmin()
                )
                seasonal_last = float(df.loc[closest_last_idx, "admissions"])

                if seasonal_last != 0:
                    ratio = seasonal_target / seasonal_last
                    forecast = last_value * ratio
                else:
                    # Fallback to persistence
                    forecast = last_value
            else:
                # Fallback to persistence if either lookup fails
                forecast = last_value
        else:
            # Long-lag branch: annual analogue logic
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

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
