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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "The parent's 0.6/0.4 weighted average of the last two observations in the ratio numerator introduces lag that degrades accuracy for a 2-week-ahead forecast. Reverting to the single last observation as the intensity estimate recovers the performance of n019 (MAE 6450.6) from the parent's n040 (MAE 7230.4), a gain of approximately 780 MAE points.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. Short-lag branch (target_lag_days <= 21): a) Set ratio_num = last_obs (the single last observation, no smoothing). b) Compute seasonal_mean_last: for k=1,2,..., anchor = last_obs_date - 364*k days; collect admissions within 4 days of each anchor; average them. c) Compute seasonal_mean_target: same procedure anchored at target_end_date. d) If both seasonal means are valid (>0): ratio = ratio_num / seasonal_mean_last; forecast = ratio * seasonal_mean_target. e) Fallback: if seasonal_mean_last is None or 0, or seasonal_mean_target is None or 0, use ratio_num as the forecast. f) Clip to max(0, forecast). 4. Long-lag branch (target_lag_days > 21): unchanged from parent (multi-year seasonal mean with 1-match and 0-match fallbacks). 5. Ensure finite and nonnegative. Write to ./working/prediction.json.", "rationale": "Ancestor n019 (single-observation ratio, MAE 6450.6) outperformed n040 (smoothed ratio, MAE 7230.4) by 780 points across all 35 origins. The smoothing was intended to reduce single-week noise but instead reduced responsiveness to the current epidemic state, which is the dominant signal for a 2-week-ahead forecast.", "title": "Revert to single-observation ratio numerator (undo smoothing)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "With last_obs=2516, seasonal_mean_last=2776 (from 2023-11-11), seasonal_mean_target=4387 (from 2023-11-25): forecast = (2516/2776)*4387 ≈ 3976, which is above the parent's smoothed forecast of ~3296."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7230.430465823322. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Two-week smoothed ratio numerator for short-lag seasonal forecasting.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     - Compute smoothed_num = 0.6 * last_obs + 0.4 * second_to_last_obs
       (or just last_obs if only one observation is available).
     - Compute seasonal_mean_last: for k=1,2,..., anchor = last_obs_date - 364*k days;
       collect admissions within 4 days of each anchor; average them.
     - Compute seasonal_mean_target: same procedure anchored at target_end_date.
     - If both seasonal means are valid (>0):
       ratio = smoothed_num / seasonal_mean_last; forecast = ratio * seasonal_mean_target.
     - Fallback: if seasonal_mean_last is None or 0, or seasonal_mean_target is None or 0,
       use smoothed_num as the forecast.
     - Clip to max(0, forecast).
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean anchored at target_end_date (unchanged from parent).
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Rationale for smoothing:
  During rapid epidemic growth, the last week alone can overstate the ratio,
  inflating the forecast. A 0.6/0.4 weighted average of the last two observations
  produces a more representative intensity estimate, reducing single-week noise.

Control trace (target_lag_days=14, short-lag branch):
  last_obs_date=2024-11-09, last_obs=2516, second_to_last=1440
  smoothed_num = 0.6*2516 + 0.4*1440 = 2085.6
  seasonal_mean_last: anchor 2023-11-10 -> match 2023-11-11 (2776)
  seasonal_mean_target: anchor 2023-11-24 -> match 2023-11-25 (4387)
  ratio = 2085.6/2776 ≈ 0.7513; forecast = 0.7513 * 4387 ≈ 3296
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def compute_seasonal_mean(df, anchor_date, first_date):
    """
    Compute mean of observations within 4 days of (anchor_date - 364*k) for k=1,2,...
    Returns None if no matches found.
    """
    matches = []
    k = 1
    while True:
        anchor = anchor_date - timedelta(days=364 * k)
        anchor_ts = pd.Timestamp(anchor)

        # Stop when anchor is before the first available observation
        if anchor_ts < first_date:
            break

        # Find the observation closest to the anchor
        diffs = (df["date"] - anchor_ts).abs()
        closest_idx = diffs.idxmin()
        diff_days = diffs.iloc[closest_idx].days

        if diff_days <= 4:
            matches.append(float(df["admissions"].iloc[closest_idx]))

        k += 1

    if len(matches) == 0:
        return None
    return float(np.mean(matches))


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days
        first_date = df["date"].iloc[0]

        if target_lag_days <= 21:
            # Short-lag branch: seasonal ratio scaling with smoothed numerator
            # Compute smoothed numerator: 0.6/0.4 weighted average of last two observations
            if len(df) >= 2:
                second_to_last = float(df["admissions"].iloc[-2])
                smoothed_num = 0.6 * last_obs + 0.4 * second_to_last
            else:
                smoothed_num = last_obs

            seasonal_mean_last = compute_seasonal_mean(df, last_obs_date, first_date)
            seasonal_mean_target = compute_seasonal_mean(
                df, target_end_date, first_date
            )

            if (
                seasonal_mean_last is not None
                and seasonal_mean_last > 0
                and seasonal_mean_target is not None
                and seasonal_mean_target > 0
            ):
                ratio = smoothed_num / seasonal_mean_last
                forecast = ratio * seasonal_mean_target
            else:
                # Fallback: use smoothed_num as the forecast
                forecast = smoothed_num

            forecast = max(0.0, forecast)
        else:
            # Long-lag branch: multi-year seasonal mean (unchanged from parent)
            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
                anchor_ts = pd.Timestamp(anchor)

                if anchor_ts < first_date:
                    break

                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    matches.append(float(df["admissions"].iloc[closest_idx]))

                k += 1

            if len(matches) >= 2:
                forecast = float(np.mean(matches))
            elif len(matches) == 1:
                forecast = float(matches[0])
            else:
                forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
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
