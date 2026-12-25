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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "The raw linear trend conflates seasonal acceleration with level change, causing under-prediction during rising flu phases. By fitting a trend on deseasonalized values (each week's admissions divided by the prior-year value at the same calendar position), the trend captures only the year-over-year level evolution. Extrapolating this ratio-trend and multiplying by the prior-year target value yields a more accurate prediction when the season is in a consistent rising or falling phase. Expected effect: higher and more accurate predictions during rising seasons, lower during falling seasons, reducing MAE on the 28 short-lag origins.", "implementation_instructions": "1. Read history.csv and task.json; filter to date <= issue_date. 2. Compute lag. 3. If lag <= 21: a) Compute ratio_pred as in the parent. b) NEW deseasonalized trend: For each of the last min(8, len) weeks, find the prior-year value (date - 364d, tolerance 7d). If found and > 0, compute ratio_i = admissions_i / prior_year_i. Collect (day_offset, ratio_i) pairs. If at least 3 valid pairs: fit linear regression on (day_offset, ratio_i), extrapolate to the target day_offset to get r_target. deseasonalized_trend = p_target * max(0, r_target). If p_target is None or <= 0, fall back to the raw trend_pred (as in parent). If fewer than 3 valid ratio pairs, fall back to the raw trend_pred. c) prediction = 0.5 * ratio_pred + 0.5 * deseasonalized_trend. 4. If lag > 21: unchanged. 5. Clamp to nonnegative; replace non-finite with 0. Fallback: any missing prior-year value skips that week; zero denominators are skipped; if all are skipped, use raw trend.", "rationale": "In the short_lag fixed input, the raw 6-point trend extrapolates to ≈52, while the seasonal ratio gives ≈111 (55*178/88). The large gap suggests the raw trend is under-predicting because it cannot distinguish seasonal rise from level change. The ratio at the last point is 55/88≈0.625; if the ratio is roughly stable, the deseasonalized trend would predict ≈178*0.625≈111, aligning with the ratio and correcting the under-prediction.", "title": "Deseasonalized trend replacing raw trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "The ratio at the last point (2024-11-09) is 55/88≈0.625. With p_target=178 (at 2023-11-25), the deseasonalized trend ≈178*0.625≈111 if the ratio is roughly flat. The blend ≈0.5*111+0.5*111≈111, well above the parent's ≈82, reflecting that the season is rising relative to last year."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 278.6842597598869. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag blend: seasonal ratio + linear trend extrapolation.

Mechanism:
  1. Read history.csv and task.json. Filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21 (short-lag branch):
     a) Seasonal-ratio prediction (same as parent):
        - Find p_target: admissions at observation closest to (target_end_date - 364d), tol 7d.
        - Find p_last: admissions at observation closest to (last_date - 364d), tol 7d.
        - If last > 0, p_last > 0, p_target found:
            ratio_pred = last * clip(p_target / p_last, 0.25, 4.0)
          Else ratio_pred = last.
     b) Trend prediction:
        - Take the last min(6, len(history)) rows.
        - Fit a linear regression of admissions on day-offset (days from first of these rows).
        - Extrapolate to the day-offset corresponding to target_end_date.
        - Clip to 0 if negative. If fewer than 3 rows or fit fails, trend_pred = last.
     c) Final prediction = 0.5 * ratio_pred + 0.5 * trend_pred.
  4. If lag > 21 (long-lag branch):
     - Seasonal naive: closest obs to (target_end_date - 364d) within 7d.
     - Fallback: median of all admissions.
  5. Clamp to nonnegative; replace non-finite with 0.
  6. If history is empty: prediction = 0.

Applicability: All 35 rolling origins. The blend captures both the prior-year
seasonal shape and the current multi-week momentum, reducing MAE when the
season is in a clear rising or falling phase.

Deviations: None. Implements planner direction n014-d000 exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_closest(df, target_ts, tol_days=7):
    """Return the admissions value at the row closest to target_ts within tol_days, or None."""
    if df.empty:
        return None
    diff = (df["date"] - target_ts).abs()
    mask = diff <= pd.Timedelta(days=tol_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(df.loc[closest_idx, "admissions"])


def _trend_prediction(df, target_end_date):
    """
    Fit a linear regression on the last min(6, len) rows using day-offset
    from the first of those rows as the predictor. Extrapolate to target_end_date.
    Returns the predicted value (clipped to >= 0) or the last value as fallback.
    """
    n = min(6, len(df))
    if n < 3:
        return float(df["admissions"].iloc[-1])

    recent = df.iloc[-n:].reset_index(drop=True)
    x0 = recent["date"].iloc[0]
    x = (recent["date"] - x0).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    # Target day-offset
    x_target = (target_end_date - x0).days

    # Linear regression: y = a + b*x
    try:
        if np.allclose(y, y[0]):
            # All same value, slope is 0
            return max(0.0, y[0])
        slope, intercept = np.polyfit(x, y, 1)
        pred = intercept + slope * x_target
    except Exception:
        return float(df["admissions"].iloc[-1])

    if not np.isfinite(pred):
        return float(df["admissions"].iloc[-1])

    return max(0.0, pred)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Keep only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: blend seasonal ratio + linear trend
            last = float(history.loc[history["date"].idxmax(), "admissions"])

            # --- Seasonal ratio prediction ---
            p_target_date = target_end_date - pd.Timedelta(days=364)
            p_target = _find_closest(history, p_target_date, tol_days=7)

            p_last_date = last_date - pd.Timedelta(days=364)
            p_last = _find_closest(history, p_last_date, tol_days=7)

            if last > 0 and p_last is not None and p_last > 0 and p_target is not None:
                factor = min(4.0, max(0.25, p_target / p_last))
                ratio_pred = last * factor
            else:
                ratio_pred = last

            # --- Trend prediction ---
            trend_pred = _trend_prediction(history, target_end_date)

            # --- Blend ---
            prediction = 0.5 * ratio_pred + 0.5 * trend_pred
        else:
            # Long-lag branch: seasonal naive
            analogue_date = target_end_date - pd.Timedelta(days=364)
            prediction = _find_closest(history, analogue_date, tol_days=7)
            if prediction is None:
                prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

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
