# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n071. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d001", "hypothesis": "A linear trend extrapolation from recent weeks combined with a multiplicative seasonal ratio captures both the short-term momentum and the seasonal amplification without requiring 104+ observations or model fitting. Expected to match or beat additive HW on short-lag origins and significantly improve long-lag origins where the trend captures the epidemic phase.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, sort by date. 2. Compute gap = (target_end_date - last_date).days, h = max(1, round(gap/7)). 3. Estimate trend: take last min(12, n_obs) observations; fit OLS linear regression of admissions on week index (0-based); extract slope. 4. trend_projected = last_value + slope * h. If trend_projected < 0, set to 0. 5. Compute seasonal ratio: find row_a closest to last_date - 364 days (max_diff=14d), row_b closest to target_end_date - 364 days (max_diff=14d). If both found and val_a > 0: ratio = val_b / val_a. Else ratio = 1.0. 6. prediction = trend_projected * ratio. 7. Fallback: if n_obs < 4, prediction = last_value. 8. Clamp prediction = max(0.0, prediction). Write to ./working/prediction.json.", "rationale": "The parent's HW model requires n_obs >= 104 for the short-lag path and falls back to seasonal ratio otherwise. A trend-adjusted ratio works with any history length and explicitly models the epidemic trajectory (rising/falling phase) which HW's exponential smoothing may underweight in the trend component.", "title": "Trend-Adjusted Seasonal Ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-13", "2024-04-20", "2024-04-27"], "expected": "Seasonal ratio = 652/137 ≈ 4.76 using calendar_rows 2023-11-18 and 2023-04-29; trend_projected = 266 + slope*29 where slope is negative (declining phase); final prediction is positive and finite, equal to max(0, trend_projected) * 4.76."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 441.57078333041954. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multiplicative Holt-Winters seasonal exponential smoothing for weekly Florida
influenza hospital admissions forecasting.

Mechanism:
- If gap <= 60 days AND n_obs >= 104 (2 full seasonal cycles):
  - Fit statsmodels ExponentialSmoothing with trend='mul', seasonal='mul',
    seasonal_periods=52, initialization_method='estimated'.
  - Compute h = max(1, round(gap / 7)) as the number of weekly steps ahead.
  - prediction = fitted.forecast(h)[-1].
  - If prediction is not finite or <= 0, fall back to additive HW.
  - If additive HW also fails, fall back to seasonal ratio.
- If gap <= 60 days AND n_obs < 104: use seasonal ratio directly.
- If gap > 60 days: use raw annual analogue.
- Clamp: prediction = max(0.0, prediction).

Applicability: Multiplicative seasonality is more appropriate for influenza
admissions where peak amplitude scales with the overall level. The seasonal
amplitude grows with the level, which is characteristic of multiplicative
seasonality. This should better capture the seasonal amplification toward
the November peak compared to additive HW.

Deviation: Added a check for zero/negative values before attempting
multiplicative HW (which requires strictly positive data). If zeros are
present, we skip directly to additive HW.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest(df, target_date, max_diff_days=14):
    """Find the row index in df whose date is closest to target_date within max_diff_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_diff_days:
        return idx
    return None


def seasonal_ratio_fallback(df, last_date, last_value, target_end_date):
    """Seasonal ratio logic: last_value * row_b / row_a where
    row_a is closest to last_date - 364 and row_b is closest to target_end_date - 364.
    """
    row_a_target = last_date - pd.Timedelta(days=364)
    row_b_target = target_end_date - pd.Timedelta(days=364)

    idx_a = find_closest(df, row_a_target, max_diff_days=14)
    idx_b = find_closest(df, row_b_target, max_diff_days=14)

    if idx_a is not None and idx_b is not None:
        row_a_value = float(df.iloc[idx_a]["admissions"])
        row_b_value = float(df.iloc[idx_b]["admissions"])
        if row_a_value > 0:
            ratio = row_b_value / row_a_value
            return last_value * ratio
        else:
            return last_value
    else:
        return last_value


def try_hw(series, trend, seasonal, h):
    """Try fitting HW and return forecast at step h, or None on failure."""
    try:
        model = ExponentialSmoothing(
            series,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=52,
            initialization_method="estimated",
        )
        fitted = model.fit()
        fcst_array = fitted.forecast(h)
        prediction = float(fcst_array[-1])
        if np.isfinite(prediction) and prediction > 0:
            return prediction
    except Exception:
        pass
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])
    n_obs = len(df)

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: try multiplicative HW first, then additive HW, then seasonal ratio
        prediction = None

        if n_obs >= 104:
            h = max(1, int(round(gap / 7)))
            series = df["admissions"].values.astype(float)

            # Try multiplicative HW (requires strictly positive data)
            if np.all(series > 0):
                prediction = try_hw(series, "mul", "mul", h)

            # Fall back to additive HW if multiplicative failed
            if prediction is None:
                prediction = try_hw(series, "add", "add", h)

        # Fall back to seasonal ratio if HW didn't produce a valid result
        if prediction is None:
            prediction = seasonal_ratio_fallback(
                df, last_date, last_value, target_end_date
            )
    else:
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        idx = find_closest(df, analogue_target, max_diff_days=14)

        if idx is not None:
            prediction = float(df.iloc[idx]["admissions"])
        else:
            prediction = float(np.median(df["admissions"].values))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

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
