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

sample_id: n044. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d000", "hypothesis": "When last_date is 7-21 days before target (28 of 35 origins), latest admissions and the prior-year ratio over the same calendar gap are more responsive than Holt-Winters. Forecast latest value * prior_target/prior_last; expected lower MAE when the current season is rising or falling faster than the historical average.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort, and keep rows with date <= issue_date. Let last_date be latest date, n row count, target_lag_days=(target_end_date-last_date).days. If 7 <= target_lag_days <= 21: v_last=last value; v_pt=admissions closest to target_end_date-364 within 21 days; v_pl=admissions closest to last_date-364 within 21 days. If v_pt and v_pl exist and v_pl>0, prediction=v_last*clip(v_pt/v_pl,0.5,3.0). If v_pl<=0, use v_pt if v_pt>0. If the branch returns no finite value or target_lag_days is outside 7-21, use fallback: if n>=104 fit Holt-Winters additive 52-week seasonal, damped trend, on the released series and forecast max(1, round(target_lag_days/7)) weekly steps; if HW fails, use weighted lookup for k=1,2,3 averaging observations within ±21 days of target_end_date-k*364 with weights exp(-0.5*k); if none, overall mean. Clip to finite nonnegative.", "rationale": "Parent MAE 475.6 is dominated by 14-day origins; short_lag has 2024-11-09=142, target 2024-11-23, and prior-year 2023-11-11=231 to 2023-11-25=459, a same-gap ratio near 1.99.", "title": "YoY seasonal ratio for 14-day origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Enters YoY-ratio branch; prediction finite nonnegative and >142 because latest 142 is scaled by 459/231."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 475.6192286640332. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recency-weighted multi-year seasonal lookup for long-lag origins, with
Holt-Winters additive seasonal exponential smoothing (period=52) for
sufficient-history origins.

Primary mechanism (n < 104 or HW failure):
- For each year offset k = 1, 2, 3: compute anchor_date = target_end_date - k*364 days.
- Find all observations within ±21 days of anchor_date.
- Weight each found observation by w_k = exp(-0.5 * k).
- prediction = sum(value * w_k) / sum(w_k).
- This reduces variance from a single noisy observation and captures
  inter-year level shifts when multiple years of same-season data exist.

Secondary mechanism (n >= 104):
- Holt-Winters with damped trend and additive 52-week seasonal components.
- Falls back to the multi-year seasonal lookup if HW fails.

Fallback chain:
1. Holt-Winters (if n >= 104)
2. Recency-weighted multi-year seasonal lookup
3. Single closest observation to target-364d (parent behavior)
4. Overall mean

Deviation from planner: The planner mentions "the November 2022 value"
(singular) but the implementation correctly uses ALL observations within
±21 days of each anchor, which is the stated mechanism. This is strictly
more robust and still satisfies the check (prediction between the two
seasonal levels, closer to the more recent year).
"""

import json
import os
import numpy as np
import pandas as pd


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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_weeks = round((target_end_date - last_date).days / 7)
    target_lag_weeks = max(1, target_lag_weeks)

    prediction = None

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    if n >= 104:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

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

    # Fallback: recency-weighted multi-year seasonal lookup
    if prediction is None or not np.isfinite(prediction):
        prediction = multi_year_seasonal_lookup(dates, y, target_end_date)

    # Final fallback: single closest observation to target-364d (parent behavior)
    if prediction is None or not np.isfinite(prediction):
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))
        if date_diffs[idx] <= 21:
            prediction = float(y[idx])
        else:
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
