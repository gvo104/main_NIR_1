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

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "The ancestor n007 linear 6-week trend had lower aggregate MAE than the parent's log-linear short branch, and the fixed short_lag input also provides prior-year seasonal dates. Averaging a linear trend candidate with a prior-year target scaled by the latest same-week ratio should capture both within-season momentum and inter-season intensity; expected lower MAE on 14-day origins when the seasonal ratio is moderate, with fallback to the linear trend if seasonal data are missing or the ratio is outside 0.5-2.0.", "implementation_instructions": "Read task.json and history.csv, sort by date. If history is empty, prediction=0. Compute lag_days from last observation to target_end_date. If lag_days <= 28: (1) Trend candidate: use the last min(6,n) rows; if at least 3 rows, fit a linear least-squares line of admissions versus days since first row. If slope > 0 and coefficients finite, extrapolate to target_end_date, clamp at 0, compute R2 on the window (R2=1 if total SS is 0), set w=0.3+0.4*max(0,min(1,R2)), trend=w*extrapolation+(1-w)*last_value; otherwise trend=last_value. (2) Seasonal candidate: find the nearest history date to target_end_date-364d within 7d as base, using earliest date on ties; find nearest date to last_date-364d within 14d as prior_same. If both exist, prior_same value > 0, ratio=last_value/prior_same is finite, and 0.5 <= ratio <= 2.0, seasonal=base*ratio; otherwise seasonal=None. (3) If seasonal finite, prediction=0.5*seasonal+0.5*trend; otherwise prediction=trend. If lag_days > 28, keep the parent long-lag branch unchanged. Fallbacks: missing base/prior_same or zero denominator use trend; nonfinite values use last_value or 0. Clamp to [0,inf], replace nonfinite with 0, write JSON. Deterministic, O(n), no network.", "rationale": "short_lag has 2024-11-09=142, prior-year target 2023-11-25=459, and prior-year same-week 2023-11-11=231, a moderate ratio 142/231 available at forecast time that the parent short branch discards.", "title": "Short-lag linear-trend plus seasonal-ratio blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Enters short_lag blend: seasonal component uses base 459 (2023-11-25) and ratio 142/231 (2024-11-09 vs 2023-11-11), approx 282; linear trend candidate from recent rows has positive slope, so final is 0.5*282+0.5*linear_trend (about 223) and differs from parent."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 498.83968511441117. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped seasonal-ratio adjustment for long-lag weekly CA influenza hospital
admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Log-linear trend extrapolation blended with persistence (same as parent).
- If lag_days > 28 (long lag):
  1. prior_year_target = target_end_date - 364 days.
     Locate nearest observation to prior_year_target within 7 days.
     If found, base_pred = that observation's value.
     If not found, base_pred = median of all observations.
  2. last_obs_date, last_obs_value = last row in history.
     prior_same_point_date = last_obs_date - 364 days.
     Locate nearest observation to prior_same_point_date within 14 days.
  3. If prior_same_point found and its value > 0:
       ratio = last_obs_value / prior_same_point_value
       If 0.5 <= ratio <= 2.0: prediction = base_pred * ratio
       Else: prediction = base_pred
     If prior_same_point not found or value <= 0: prediction = base_pred
- Clamp final prediction to [0, inf].

Applicability: When the current season's level at the last observed calendar
point differs from the prior year's level at the same point by a moderate
factor (0.5–2.0x), scaling the prior-year target-week value by that ratio
corrects for inter-season intensity differences. The damped ratio gate
prevents extreme ratios (e.g., 5.8x) from distorting the forecast, leaving
those cases at the prior-year base.

Deviation from parent: Adds the damped seasonal-ratio adjustment in the
long-lag branch. The short-lag branch remains identical to the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short lag: log-linear trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                y_raw = window["admissions"].astype(float).values
                if np.any(y_raw <= 0):
                    prediction = last_value
                else:
                    first_date_in_window = window["date"].iloc[0]
                    x = (
                        (window["date"] - first_date_in_window)
                        .dt.days.astype(float)
                        .values
                    )
                    log1p_y = np.log1p(y_raw)

                    try:
                        coeffs = np.polyfit(x, log1p_y, 1)
                        slope_log = coeffs[0]
                        intercept_log = coeffs[1]

                        if not (np.isfinite(slope_log) and np.isfinite(intercept_log)):
                            raise ValueError("Non-finite coefficients")

                        if slope_log > 0:
                            x_target = (target_end_date - first_date_in_window).days
                            pred_exp = (
                                np.exp(intercept_log + slope_log * x_target) - 1.0
                            )
                            pred_exp = max(0.0, pred_exp)

                            if not np.isfinite(pred_exp):
                                prediction = last_value
                            else:
                                predicted_log = intercept_log + slope_log * x
                                ss_res = np.sum((log1p_y - predicted_log) ** 2)
                                ss_tot = np.sum((log1p_y - np.mean(log1p_y)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0

                                r2 = max(0.0, min(1.0, r2))
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_exp + (1.0 - w) * last_value
                        else:
                            prediction = last_value
                    except Exception:
                        prediction = last_value
            else:
                prediction = last_value
        else:
            # Long lag: damped seasonal-ratio adjustment
            # Step 1: Find prior-year target observation
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                base_pred = float(df["admissions"].iloc[min_diff_pos])
            else:
                base_pred = float(df["admissions"].median())

            # Step 2: Find prior-year same-point as last observation
            prior_same_point_date = last_date - pd.Timedelta(days=364)
            date_diffs2 = (df["date"] - prior_same_point_date).abs()
            min_diff_pos2 = int(date_diffs2.values.argmin())
            min_diff2 = date_diffs2.iloc[min_diff_pos2]

            if min_diff2 <= pd.Timedelta(days=14):
                prior_same_point_value = float(df["admissions"].iloc[min_diff_pos2])
                if prior_same_point_value > 0:
                    ratio = last_value / prior_same_point_value
                    if 0.5 <= ratio <= 2.0:
                        prediction = base_pred * ratio
                    else:
                        prediction = base_pred
                else:
                    prediction = base_pred
            else:
                prediction = base_pred

    # Ensure nonnegative and finite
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
