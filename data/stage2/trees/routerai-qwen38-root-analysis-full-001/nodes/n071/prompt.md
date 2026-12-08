# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n071. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d001", "hypothesis": "The ratio of consecutive YoY ratios (momentum) captures whether the current season is accelerating or decelerating relative to last year at the same phase. A damped momentum adjustment to the single-ratio prediction should reduce MAE on the 28 short-lag origins by correcting for phases where the season is strengthening faster than last year.", "implementation_instructions": "Steps: 1) Load history.csv and task.json. 2) Compute h as in parent. 3) If h <= 4 (short-lag): a) Find S_target as in parent (nearest ±14d of target_end_date - 364d). b) Compute ratio_1 = last_obs / ref_1 where ref_1 = nearest obs within ±14d of (last_obs_date - 364d). c) Compute ratio_2 = second_last_obs / ref_2 where ref_2 = nearest obs within ±14d of (second_last_obs_date - 364d). d) If both ratios valid and ratio_2 > 0: momentum = ratio_1 / ratio_2; damped = momentum ** 0.3; adjusted_ratio = ratio_1 * damped; prediction = S_target * clip(adjusted_ratio, 0.3, 3.0). e) If ratio_2 not available or zero: prediction = S_target * clip(ratio_1, 0.3, 3.0) (parent fallback). 4) If h > 4: use parent's S_target logic. 5) Ensure finite nonnegative. Fallbacks: if S_target not found, use month-mean then overall mean. If ref_1 not found or zero, use S_target directly. Required inputs: history.csv, task.json only.", "rationale": "The short_lag case shows recent values 1440→2516 (74% week-over-week growth) while the YoY ratio is only 0.906, indicating the current season is accelerating relative to last year's pace. The parent's single ratio (0.906) under-predicts because it does not account for this relative acceleration.", "title": "Momentum-damped seasonal ratio for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Prediction should exceed the parent's 3975 (=4387*0.906) because momentum = ratio_1/ratio_2 > 1 (season accelerating vs last year), so adjusted_ratio > 0.906 and prediction = 4387 * clip(adjusted_ratio, 0.3, 3.0) > 3975."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4814.37700838645. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Single most-recent year-over-year seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference S_target for the target week (target_end_date - 364 days)
  using nearest-observation search within ±14 days (expanding to ±28 if needed).
- For short-lag origins (h <= 4 weeks): takes the single most recent observation,
  computes its 52-week-prior reference (obs_date - 364 days) using the same
  nearest-value search, computes ratio = obs_value / ref_value, clips to [0.3, 3.0],
  and sets prediction = S_target * ratio.
- For long-lag origins (h > 4 weeks): uses S_target directly (pure seasonal naive).

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and a valid 52-week-prior reference exists in the history.
- The single-ratio mechanism captures the dominant seasonal signal without
  dilution from older observations that may reflect different seasonal phases.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in target month ± 1 month.
3. If that subset is empty, use overall mean.
4. If ref_value for the last observation is not found or is zero, fall back to S_target.
5. If S_target is zero or not found, use overall mean.
6. Ensure prediction is finite and nonnegative.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        h = (target_end_date - last_obs_date).days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: single most recent YoY ratio
                obs_date = last_obs_date
                obs_value = last_obs_value

                # 52-week-prior reference date
                ref_date = obs_date - pd.Timedelta(days=364)
                ref_value = find_nearest_value(df, ref_date, window_days=14)

                if ref_value is not None and ref_value > 0:
                    ratio = obs_value / ref_value
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    prediction = S_target * ratio
                else:
                    # ref_value not found or zero: fall back to S_target
                    prediction = S_target
            else:
                # Long-lag: pure seasonal naive
                prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,
                target_month,
                (target_month % 12) + 1,
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
