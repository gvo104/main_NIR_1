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

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "When the current season's level at the last observed calendar point differs from the prior year's level at the same point by a moderate factor (0.5–2.0x), scaling the prior-year target-week value by that ratio corrects for inter-season intensity differences, reducing error on the 7 long-lag origins.", "implementation_instructions": "Read task.json and history.csv. Compute lag_days. If lag_days > 28: (1) Find prior_year_target = target_end_date - 364d. Locate nearest observation to prior_year_target within 7 days; if none, use median as base_pred. (2) Find last_obs_date and last_obs_value. Locate nearest observation to (last_obs_date - 364d) within 14 days; if found and its value > 0, compute ratio = last_obs_value / prior_same_point_value. (3) If 0.5 <= ratio <= 2.0: prediction = base_pred * ratio. Else: prediction = base_pred. (4) If no prior_same_point found or its value <= 0: prediction = base_pred (no adjustment). If lag_days <= 28: use linear OLS trend blended with persistence (same as direction 1). Clamp to [0, inf]. Fallback: any missing prerequisite (zero denominator, no observation in window) yields base_pred unchanged.", "rationale": "In the long_lag case, last observation 2024-04-27=151 while prior-year same-point 2023-04-29=26 (ratio 5.8, extreme); the prior-year target 2023-11-18=360 is used directly. A damped ratio gated to [0.5, 2.0] would leave this case unchanged but adjust cases where seasons track at different but comparable intensities.", "title": "Damped seasonal-ratio adjustment for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Ratio = 151/26 = 5.8 exceeds upper bound 2.0; damped-ratio branch NOT taken; prediction equals base_pred = 360 (prior-year same-week value at 2023-11-18)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 498.83968511441117. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Log-linear trend extrapolation blended with persistence for weekly CA influenza
hospital admissions (short-lag branch), with prior-year same-week for long lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * If any y <= 0, fall back to persistence (last_value).
  * Otherwise fit log(1+y) vs x (day-offsets from first date in window) via
    np.polyfit(x, log(1+y), 1).
  * If slope_log > 0:
    - pred_exp = exp(intercept_log + slope_log * x_target) - 1, clamped to >= 0.
    - Compute R2 of the log-linear fit.
    - Blend weight w = 0.3 + 0.4 * R2 (range 0.3-0.7).
    - prediction = w * pred_exp + (1 - w) * last_value.
  * If slope_log <= 0: prediction = last_value.
  * If polyfit raises or produces non-finite values: prediction = last_value.
- If lag_days > 28 (long lag):
  * Use the nearest prior-year same-week observation (target_end_date - 364 days)
    within 7 days; if none found, use the overall median.
- Clamp final prediction to [0, inf].

Applicability: Influenza admissions grow approximately exponentially during the
rising phase. A log-linear fit captures this acceleration, producing higher
predictions than a linear blend when growth is rapid and sustained, reducing
under-prediction during steep uptrends.

Deviation from parent: Replaces the linear OLS trend in the short-lag branch
with a log-linear fit on log(1+y), blended with persistence using an R2-weighted
coefficient. All other logic (long-lag branch, clamping, output) remains
identical to the parent.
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
                # Check if any y <= 0; if so, fall back to persistence
                y_raw = window["admissions"].astype(float).values
                if np.any(y_raw <= 0):
                    prediction = last_value
                else:
                    # Use actual day-offsets from the first date in the window
                    first_date_in_window = window["date"].iloc[0]
                    x = (
                        (window["date"] - first_date_in_window)
                        .dt.days.astype(float)
                        .values
                    )
                    log1p_y = np.log1p(y_raw)

                    try:
                        # Fit log(1+y) = intercept_log + slope_log * x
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
                                # Compute R2 of the log-linear fit
                                predicted_log = intercept_log + slope_log * x
                                ss_res = np.sum((log1p_y - predicted_log) ** 2)
                                ss_tot = np.sum((log1p_y - np.mean(log1p_y)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0  # trivial case: all values identical

                                # Clamp R2 to [0, 1] for safety
                                r2 = max(0.0, min(1.0, r2))

                                # Blend weight: 0.3 to 0.7
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_exp + (1.0 - w) * last_value
                        else:
                            # Non-positive slope: use persistence
                            prediction = last_value
                    except Exception:
                        # Fallback if polyfit fails
                        prediction = last_value
            else:
                # Not enough points for a reliable trend
                prediction = last_value
        else:
            # Long lag: prior-year same-week within 7 days, else median
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                prediction = float(df["admissions"].median())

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
