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

sample_id: n090. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d000", "hypothesis": "At 7-21 day lags, the latest value plus prior-year same-gap ratio is responsive but noisy, while Holt-Winters fitted seasonal state is more stable. A 75/25 blend of Holt-Winters and the parent's YoY ratio prediction should reduce large short-lag errors while retaining responsiveness when the current season deviates from the prior year.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv, sort by date, keep date <= issue_date, and compute target_lag_days from last_date to target_end_date. If 7 <= target_lag_days <= 21: compute HW forecast with statsmodels ExponentialSmoothing(y, trend='add', damped_trend=True, seasonal='add', seasonal_periods=52, initialization_method='estimated') for max(1, round(target_lag_days/7)) weeks when n >= 104, then hw=max(0, forecast[-1]) if finite. Compute ratio_pred as in parent: v_last=y[-1], v_pt closest to target_end_date-364d within 21d, v_pl closest to last_date-364d within 21d; if v_pl > 0 use v_last*clip(v_pt/v_pl,0.5,3.0), else if v_pt > 0 use v_pt. If both hw and ratio_pred are finite, prediction=0.75*hw+0.25*ratio_pred; if one is finite, use it; otherwise use multi-year seasonal lookup then overall mean. Clip to finite nonnegative.", "rationale": "The parent's aggregate MAE 509.68 is worse than ancestor n009's Holt-Winters MAE 436.27, and n044 changed the primary mechanism for the 28 short-lag origins, so the pure YoY replacement is the plausible source of stagnation.", "title": "Hybrid short-lag Holt-Winters with guarded YoY ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "The 14-day hybrid branch is taken; the YoY component is 142*(459/231)=282.16, and the final prediction is 0.75*Holt-Winters_forecast + 0.25*282.16 after clipping."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 509.6819912808673. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
YoY seasonal ratio for short-lag origins (7-21 days), with Holt-Winters
and multi-year seasonal lookup as fallbacks.

Primary mechanism (7 <= target_lag_days <= 21):
- v_last = last observed admissions value
- v_pt = admissions on the date closest to (target_end_date - 364 days), within 21 days
- v_pl = admissions on the date closest to (last_date - 364 days), within 21 days
- If v_pl > 0: prediction = v_last * clip(v_pt / v_pl, 0.5, 3.0)
- If v_pl <= 0 and v_pt > 0: prediction = v_pt
- Rationale: When the last observation is only 1-3 weeks before the target,
  the prior-year ratio over the same calendar gap is more responsive than
  Holt-Winters, especially when the current season is rising or falling
  faster than the historical average.

Fallback (target_lag_days outside 7-21, or YoY ratio produces no finite value):
1. Holt-Winters additive 52-week seasonal, damped trend (if n >= 104)
2. Recency-weighted multi-year seasonal lookup (k=1,2,3, weights exp(-0.5*k))
3. Overall mean

All predictions clipped to finite nonnegative values.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(dates, y, anchor_date, max_days=21):
    """
    Find the admissions value on the date closest to anchor_date,
    provided it is within max_days. Returns None if no observation
    is within the window.
    """
    date_diffs = np.abs((dates - anchor_date).days).values
    min_diff = np.min(date_diffs)
    if min_diff > max_days:
        return None
    idx = int(np.argmin(date_diffs))
    return float(y[idx])


def multi_year_seasonal_lookup(dates, y, target_end_date):
    """
    For each year offset k=1,2,3, find observations within ±21 days of
    target_end_date - k*364. Weight each by exp(-0.5*k).
    Return the weighted average, or None if no observations found.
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
    return float(np.sum(values * weights) / total_weight)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date (defensive filter)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days

    prediction = None

    # Primary: YoY seasonal ratio for short lags (7-21 days)
    if 7 <= target_lag_days <= 21:
        v_last = float(y[-1])

        # v_pt: admissions closest to target_end_date - 364 days
        anchor_pt = target_end_date - pd.Timedelta(days=364)
        v_pt = find_closest_value(dates, y, anchor_pt, max_days=21)

        # v_pl: admissions closest to last_date - 364 days
        anchor_pl = last_date - pd.Timedelta(days=364)
        v_pl = find_closest_value(dates, y, anchor_pl, max_days=21)

        if v_pt is not None and v_pl is not None:
            if v_pl > 0:
                ratio = v_pt / v_pl
                ratio = float(np.clip(ratio, 0.5, 3.0))
                prediction = v_last * ratio
            elif v_pt > 0:
                prediction = v_pt

    # Fallback 1: Holt-Winters if n >= 104
    if prediction is None or not np.isfinite(prediction):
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

    # Fallback 2: recency-weighted multi-year seasonal lookup
    if prediction is None or not np.isfinite(prediction):
        prediction = multi_year_seasonal_lookup(dates, y, target_end_date)

    # Fallback 3: overall mean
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
