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

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "Blending HW with a seasonal-differencing forecast (y[−1] + (SN − LY_recent)) captures last year's week-over-week seasonal acceleration directly on the most recent level, reducing the smoothing lag that damped-trend HW introduces during rapid onset or decline.", "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days and target_lag_weeks as in parent. Compute seasonal_naive (SN) = observation closest to (target_end_date − 364d), valid if within 21d. Compute LY_recent = observation closest to (last_date − 364d), valid if within 21d. Fit HW as in parent (n≥104, additive damped trend, 52-week seasonal). In the short-lag branch (target_lag_days ≤ 14 and HW available): if both SN and LY_recent are valid, compute seasonal_diff = y[−1] + (SN − LY_recent); prediction = 0.5*HW + 0.5*seasonal_diff. If LY_recent is unavailable, fall back to the parent's existing logic (CV gate with 0.6*HW+0.4*SN or pure HW). In the long-lag branch, use the pooled seasonal anchor from Direction 1. Clip to max(0, prediction); ensure finite with fallback mean(y).", "rationale": "In the short_lag case, recent values show rapid rise (30→30→70→130→89→142). The seasonal-differencing component = 142 + (459−231) = 370 applies last year's November acceleration (231→459) to this year's current level, a mechanism fundamentally different from HW's parametric exponential smoothing.", "title": "Seasonal differencing blend for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Seasonal-differencing component = 142 + (459 − 231) = 370; final prediction = 0.5 * HW_forecast + 0.5 * 370, where HW_forecast is the damped-trend HW 2-week-ahead value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 422.05542752325374. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-gated blend: Holt-Winters with seasonal naive anchor, gated on recent trend strength.

Mechanism:
- Read task.json and history.csv.
- Compute target_lag_days = (target_end_date - last_observed_date).days
- Compute target_lag_weeks = max(1, round(target_lag_days / 7))
- Compute seasonal_naive: observation closest to (target_end_date - 364 days), if within 21 days.
- If n >= 104: fit ExponentialSmoothing (additive damped trend, additive 52-week seasonal, estimated init).
- Compute trend_strength: CV of last 4 values (std / max(mean, 1)). If n < 4, CV = 1.0.
- Decision logic:
  - If target_lag_days <= 14 AND HW available:
    - If CV > 0.25 (strong trend): prediction = HW forecast (no blend)
    - Else (flat): if seasonal_naive available, prediction = 0.6*HW + 0.4*seasonal_naive; else HW
  - If target_lag_days > 14 OR n < 104: prediction = seasonal_naive if available, else mean(y)
- Clip to max(0, prediction); ensure finite with fallback mean(y).

Rationale:
During rapid seasonal onset or decline (high CV of recent values), the damped-trend HW model
is more responsive and the seasonal naive from last year may be misleading (e.g., last year's
peak was at a different magnitude). In stable/flat periods (low CV), the seasonal naive provides
a useful anchor from the same season last year, and blending helps.

Deviation from parent: The parent always blended 0.6*HW + 0.4*seasonal_naive when both were
available. This version gates the blend on recent trend strength, using pure HW when the recent
trend is strong (CV > 0.25) to avoid pulling the forecast toward a potentially uninformative
seasonal anchor during rapid changes.
"""

import json
import os
import numpy as np
import pandas as pd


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
    target_lag_days = (target_end_date - last_date).days
    target_lag_weeks = max(1, round(target_lag_days / 7))

    # Compute seasonal naive anchor
    seasonal_naive = None
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs = np.abs((dates - target_minus_52w).days).values
    idx_sn = int(np.argmin(date_diffs))
    if date_diffs[idx_sn] <= 21:
        seasonal_naive = float(y[idx_sn])

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    hw_forecast = None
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
            hw_forecast = float(forecast[-1])
        except Exception:
            hw_forecast = None

    # Compute trend strength: CV of last 4 values
    if n >= 4:
        last4 = y[-4:]
        cv = float(np.std(last4)) / max(float(np.mean(last4)), 1.0)
    else:
        cv = 1.0

    # Decision logic
    if target_lag_days <= 14 and hw_forecast is not None and np.isfinite(hw_forecast):
        if cv > 0.25:
            # Strong trend: use pure HW
            prediction = hw_forecast
        else:
            # Flat: blend with seasonal naive if available
            if seasonal_naive is not None:
                prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive
            else:
                prediction = hw_forecast
    else:
        # Long lag or insufficient data for HW
        if seasonal_naive is not None:
            prediction = seasonal_naive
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
