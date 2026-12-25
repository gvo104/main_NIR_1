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

sample_id: n030. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d000", "hypothesis": "The parent's short-lag branch uses only the last observation's level scaled by a prior-year ratio, discarding the multi-week momentum of the current season. Blending a linear trend extrapolation (fit on last 4-6 weeks, projected to target_end_date) with the seasonal-ratio prediction at 50/50 weight captures both the current trajectory and the prior-year seasonal shape, reducing MAE when the season is in a clear rising or falling phase.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. Filter to date <= issue_date. 2. Compute lag = (target_end_date - last_date).days. 3. If lag <= 21 (short-lag branch): a) Compute the seasonal-ratio prediction exactly as the parent: find p_target (closest obs to target_end_date - 364d, tol 7d) and p_last (closest obs to last_date - 364d, tol 7d). If last>0, p_last>0, p_target found: ratio_pred = last * clip(p_target/p_last, 0.25, 4.0). Else ratio_pred = last. b) Compute the trend prediction: take the last min(6, len(history)) rows. Fit a linear regression of admissions on day-index (0-based from first of these rows). Extrapolate to the day-index corresponding to target_end_date. If the extrapolated value is negative, clip to 0. If fewer than 3 rows, set trend_pred = last. c) Final prediction = 0.5 * ratio_pred + 0.5 * trend_pred. 4. If lag > 21 (long-lag branch): use the parent's seasonal naive (closest obs to target_end_date - 364d within 7d; fallback median). 5. Clamp to nonnegative, replace non-finite with 0. Fallback: if history is empty, prediction = 0. If trend fit fails (e.g., all same value), trend_pred = last.", "rationale": "In the short_lag fixed input, the last 6 weeks are 7, 0, 5, 7, 15, 55 — a strong upward trend. The parent's ratio gives 55*(178/88)≈111, but a linear fit extrapolated 2 weeks gives ≈52. The true value likely lies between these, and the blend is more robust to either the trend being noisy or the ratio being miscalibrated.", "title": "Short-lag blend: seasonal ratio + linear trend extrapolation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Short-lag branch taken (lag=14). Seasonal ratio = 178/88 ≈ 2.02, ratio_pred ≈ 111. Linear trend slope over last 6 weeks is positive. Blended prediction is strictly between the trend-only extrapolation (~52) and the ratio-only prediction (~111), i.e. between 50 and 112."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 333.86994023773514. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag multiplicative seasonal-ratio forecast.

Mechanism:
  1. Compute lag = (target_end_date - last_observation_date).days.
  2. If lag <= 21 (short-lag branch):
     - Let last = admissions at the most recent observation.
     - Find p_target: the admissions value at the observation closest to
       (target_end_date - 364 days), within a 7-day tolerance.
     - Find p_last: the admissions value at the observation closest to
       (last_date - 364 days), within a 7-day tolerance.
     - If last > 0, p_last > 0, and p_target is found:
         factor = clip(p_target / p_last, 0.25, 4.0)
         prediction = last * factor
       This captures the prior-year seasonal slope between the comparable
       last week and the target week, scaled to the current level.
     - Otherwise fall back to persistence: prediction = last.
  3. If lag > 21 (long-lag branch):
     - Use the prior-year same-week value (seasonal naive): closest
       observation to (target_end_date - 364 days) within 7 days.
     - Fallback: median of all admissions if no match.
     - If history is empty: prediction = 0.
  4. Clamp to nonnegative; replace non-finite values with 0.

Applicability: Works for all 35 rolling origins. The short-lag branch
improves on plain persistence by incorporating the prior-year seasonal
trajectory when both anchor points exist and the denominator is nonzero.

Deviations: None. Implements the planner direction n006-d000 exactly.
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
            # Short-lag branch: multiplicative seasonal ratio
            last = float(history.loc[history["date"].idxmax(), "admissions"])

            # Prior-year anchor for the target week
            p_target_date = target_end_date - pd.Timedelta(days=364)
            p_target = _find_closest(history, p_target_date, tol_days=7)

            # Prior-year anchor for the last observed week
            p_last_date = last_date - pd.Timedelta(days=364)
            p_last = _find_closest(history, p_last_date, tol_days=7)

            if last > 0 and p_last is not None and p_last > 0 and p_target is not None:
                factor = min(4.0, max(0.25, p_target / p_last))
                prediction = last * factor
            else:
                prediction = last
        else:
            # Long-lag branch: seasonal naive (same as parent)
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
