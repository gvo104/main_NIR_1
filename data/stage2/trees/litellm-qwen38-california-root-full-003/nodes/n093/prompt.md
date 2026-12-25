# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "A single prior-year observation is noisy; averaging across k=1,2 prior years with exp(-0.5k) decay weights reduces variance and provides a more robust seasonal level estimate for the 7 long-lag origins where only 83 rows are available.", "implementation_instructions": "In the target_lag_days >= 91 branch, replace the level-shift block with: prediction = multi_year_seasonal_lookup(dates, y, target_end_date). This function searches for observations within ±21 days of target_end_date - k*364 for k=1,2,3, weighting each by exp(-0.5*k). If it returns None, fall through to the existing fallback chain (HW if n>=104, then overall mean). Remove the prior_target, prior_same, shift, and clip logic. All short-lag HW code remains unchanged.", "rationale": "The existing multi_year_seasonal_lookup function is already implemented in the parent code but is never reached for long-lag origins because the level-shift always produces a finite value first, short-circuiting the fallback chain.", "title": "Multi-year weighted seasonal average for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29"], "expected": "k=1 anchor is 2023-11-18 (admissions 360, weight 0.607); k=2 anchor is 2022-11-20 (some observation from history, weight 0.368). Prediction is their weighted average, closer to 360 than to the 2022 value. The result should be in the range [min(360, v2022), max(360, v2022)] and strictly between the two unless only one year is found."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 444.99988777005206. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Level-shifted prior-year seasonal lookup for weekly California influenza
hospital admissions.

Primary mechanism (target_lag_days >= 91):
- prior_target: observation closest to target_end_date - 364 days (within 21 days)
- prior_same: observation closest to last_date - 364 days (within 7 days)
- current: the last observation value
- shift = current - prior_same (level difference between current and prior season)
- If prior_target > 0, clip shift to [-0.75*prior_target, 0.75*prior_target]
- prediction = prior_target + shift

This captures the idea that if the current season is running above (or below)
last year at the same calendar point, the target week should also be adjusted
by that level shift.

Fallback chain (when target_lag_days < 91 or level-shift branch fails):
1. Holt-Winters additive seasonal (period=52, damped trend) if n >= 104
2. Recency-weighted multi-year seasonal lookup (k=1,2,3, weights exp(-0.5*k))
3. Overall mean

All date alignment uses calendar dates from task.json, never row offsets.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(dates, y, anchor_date, max_days):
    """Find the value of the observation closest to anchor_date within max_days.
    Returns None if no observation is within max_days."""
    date_diffs = np.abs((dates - anchor_date).days)
    min_diff = np.min(date_diffs)
    if min_diff > max_days:
        return None
    idx = int(np.argmin(date_diffs))
    return float(y[idx])


def multi_year_seasonal_lookup(dates, y, target_end_date):
    """
    For each year offset k=1,2,3, find observations within ±21 days of
    target_end_date - k*364. Weight by exp(-0.5*k). Return weighted average.
    Returns None if no observations found in any year.
    """
    values = []
    weights = []

    for k in range(1, 4):
        anchor_date = target_end_date - pd.Timedelta(days=364 * k)
        date_diffs = np.abs((dates - anchor_date).days).values
        mask = date_diffs <= 21
        if np.any(mask):
            w_k = np.exp(-0.5 * k)
            for i in np.where(mask)[0]:
                values.append(y[i])
                weights.append(w_k)

    if not values:
        return None

    values = np.array(values)
    weights = np.array(weights)
    total_weight = np.sum(weights)
    if total_weight == 0:
        return None
    prediction = np.sum(values * weights) / total_weight
    return float(prediction)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date (safety filter)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days

    prediction = None

    # Primary mechanism: Level-shifted prior-year seasonal lookup
    if target_lag_days >= 91:
        # prior_target: closest observation to target_end_date - 364 within 21 days
        anchor_prior_target = target_end_date - pd.Timedelta(days=364)
        prior_target = find_closest_value(dates, y, anchor_prior_target, 21)

        # prior_same: closest observation to last_date - 364 within 7 days
        anchor_prior_same = last_date - pd.Timedelta(days=364)
        prior_same = find_closest_value(dates, y, anchor_prior_same, 7)

        current = float(y[-1])

        if prior_target is not None and prior_same is not None:
            shift = current - prior_same
            if prior_target > 0:
                max_shift = 0.75 * prior_target
                shift = float(np.clip(shift, -max_shift, max_shift))
            prediction = prior_target + shift
            if not np.isfinite(prediction):
                prediction = None

    # Fallback chain
    if prediction is None or not np.isfinite(prediction):
        # Try Holt-Winters if we have enough data (at least 2 full seasons)
        if n >= 104:
            try:
                from statsmodels.tsa.holtwinters import ExponentialSmoothing

                target_lag_weeks = max(1, round(target_lag_days / 7))
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    damped_trend=True,
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                forecast = fitted.forecast(target_lag_weeks)
                prediction = float(forecast[-1])
            except Exception:
                prediction = None

        # Recency-weighted multi-year seasonal lookup
        if prediction is None or not np.isfinite(prediction):
            prediction = multi_year_seasonal_lookup(dates, y, target_end_date)

        # Final fallback: overall mean
        if prediction is None or not np.isfinite(prediction):
            prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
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
