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

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d001", "hypothesis": "The seasonal naive is informative when the current season is tracking stably (flat recent trend) but harmful during rapid onset or decline. Gating the blend on recent trend strength (coefficient of variation of last 4 values) allows the seasonal naive to contribute in stable periods while deferring to HW during rapid changes, capturing the blend's benefit where it exists without its cost during onset.", "implementation_instructions": "1. Read task.json and history.csv as in parent.\n2. Compute target_lag_days, target_lag_weeks, seasonal_naive (closest to target-364d, within 21d).\n3. If n >= 104: fit ExponentialSmoothing (add damped trend, additive 52-week seasonal, estimated init). Get HW forecast.\n4. Compute trend_strength: if n >= 4, cv = std(last 4 values) / max(mean(last 4 values), 1). If n < 4, cv = 1.0.\n5. If target_lag_days <= 14 AND HW available:\n   - If cv > 0.25 (strong trend): prediction = HW forecast (no blend).\n   - Else (flat): if seasonal_naive available, prediction = 0.6*HW + 0.4*seasonal_naive; else prediction = HW.\n6. If target_lag_days > 14 OR n < 104: prediction = seasonal_naive if available, else mean(y).\n7. Clip to max(0, prediction); ensure finite with fallback mean(y).\n8. Write to ./working/prediction.json.", "rationale": "In the short_lag case, the last 4 values (70,130,89,142) have CV≈0.27, indicating rapid seasonal onset where the seasonal naive (459) is uninformative. In a flat period (e.g., summer with values around 20-30), the seasonal naive from last year's same summer week would be a reasonable anchor and the blend could help.", "title": "Trend-gated blend: HW only when recent trend is strong", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26", "2024-10-19"], "expected": "Last 4 values (70,130,89,142) have CV≈0.27 > 0.25 threshold, so the code takes the strong-trend branch and uses pure HW without blending. Prediction should be a HW 2-week forecast (~150-200 range), not pulled toward seasonal naive 459."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 482.592574262703. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Blend Holt-Winters with seasonal naive anchor for weekly California influenza
hospital admissions forecasting.

Mechanism:
- For histories with >= 104 rows (2 full seasons): fit ExponentialSmoothing
  (additive damped trend, additive 52-week seasonal, estimated initialization).
  Forecast target_lag_weeks steps ahead.
- Compute seasonal_naive: the observation closest to (target_end_date - 364 days).
  If within 21 days, use that value as the seasonal anchor.
- If both HW forecast and seasonal_naive are available:
  prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive
- If HW is available but seasonal_naive is not: use hw_forecast.
- If HW is not available (n < 104 or fit fails): use seasonal_naive if available,
  else overall mean.

Rationale:
For short-lag origins during rapid seasonal onset, the damped-trend HW model
under-predicts because the damping factor attenuates the trend. Blending with
the seasonal naive (last year same week) anchors the forecast to the previous
year's peak magnitude, reducing under-prediction when the current season is
tracking at or above last year's level.

Deviation from parent: The parent used HW alone when n >= 104 and seasonal
naive only as a fallback. This version blends the two when both are available,
which should improve accuracy particularly during seasonal onset periods.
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
    target_lag_weeks = round((target_end_date - last_date).days / 7)
    target_lag_weeks = max(1, target_lag_weeks)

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

    # Combine forecasts
    if hw_forecast is not None and np.isfinite(hw_forecast):
        if seasonal_naive is not None:
            prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive
        else:
            prediction = hw_forecast
    else:
        # HW not available: use seasonal naive or mean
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
