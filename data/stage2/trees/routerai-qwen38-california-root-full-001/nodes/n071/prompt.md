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

sample_id: n071. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d001", "hypothesis": "The parent's long-lag branch uses a single prior-year point (or median fallback), discarding the full seasonal structure visible in 83+ rows of history. A harmonic regression with annual and semi-annual Fourier terms plus a linear trend, fitted on all available observations, should produce more accurate long-horizon forecasts by capturing the seasonal shape and any interannual trend.", "implementation_instructions": "Steps: (1) Compute lag_days. If lag_days > 28, enter long-lag branch. (2) Assign t = (date - first_date).days / 7.0 to each observation (week index from start). (3) Construct design matrix X with columns: [1, t, cos(2πt/52), sin(2πt/52), cos(4πt/52), sin(4πt/52)]. (4) Fit y = X @ beta via numpy.linalg.lstsq. (5) Compute t_target = (target_end_date - first_date).days / 7.0 and construct x_target = [1, t_target, cos(2πt_target/52), sin(2πt_target/52), cos(4πt_target/52), sin(4πt_target/52)]. (6) pred_harmonic = x_target @ beta, clamped to >= 0. (7) Compute R2 of the harmonic fit. If R2 < 0 or n < 60, fall back to parent's long-lag logic (prior-year same-week within 7 days, else median). (8) If R2 >= 0, blend: prediction = 0.6 * pred_harmonic + 0.4 * prior_year_value (where prior_year_value is the nearest observation to target_end_date - 364 days within 14 days; if not found, use median). (9) Fallback: any exception or non-finite result yields parent's long-lag prediction. (10) For short-lag (lag_days <= 28), use parent's logic unchanged. Required inputs: history.csv, task.json. Deterministic, no randomness.", "rationale": "In the long_lag fixed input, the history spans 2022-10-01 to 2024-04-27 (83 rows, ~1.6 years), containing a full fall-2022 through spring-2024 cycle. The prior-year same-week for target 2024-11-16 is 2023-11-18 (value 360), but the spring-2024 level (~150-180) is far above spring-2023 (26 at 2023-04-29), suggesting this year's season may differ in amplitude from last year's. A harmonic model fitted on all data can capture this interannual shift.", "title": "Harmonic seasonal regression for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "With 83 rows (n >= 60) the harmonic model engages. The fitted model should produce a positive prediction for the November target. The blend with prior-year value 360 (2023-11-18) yields a prediction in the range [100, 450], differing from the parent's raw 360 due to the harmonic trend component reflecting the elevated spring-2024 level (151 at 2024-04-27) versus spring-2023 (26 at 2023-04-29)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 476.97198253166675. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear OLS trend extrapolation blended with persistence for weekly CA influenza
hospital admissions (short-lag branch), with prior-year same-week for long lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * If any y <= 0 or window size < 3, fall back to persistence (last_value).
  * Otherwise fit y = a + b*x via np.polyfit where x is day-offset from the
    first date in the window.
  * If b > 0:
    - pred_trend = a + b * x_target, clamped to >= 0.
    - Compute R2 of the linear fit (1 - ss_res/ss_tot; fallback R2=1 if ss_tot < 1e-12).
    - Blend weight w = 0.3 + 0.4 * clamp(R2, 0, 1).
    - prediction = w * pred_trend + (1 - w) * last_value.
  * If b <= 0: prediction = last_value.
  * If polyfit raises or produces non-finite values: prediction = last_value.
- If lag_days > 28 (long lag):
  * Use the nearest prior-year same-week observation (target_end_date - 364 days)
    within 7 days; if none found, use the overall median.
- Clamp final prediction to [0, inf].
- Fallback: any exception yields last_value (or 0 if n==0).

Applicability: During moderate weekly growth typical of CA flu onset, a linear
trend on raw admissions produces less aggressive predictions than a log-linear
fit, better matching actual week-over-week increments and reducing MAE on
short-lag origins.

Deviation from parent (n016): Replaces the log-linear fit on log(1+y) in the
short-lag branch with a linear OLS fit on raw admissions. The blend weight
formula and long-lag logic remain identical.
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
            # Short lag: linear OLS trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                y_raw = window["admissions"].astype(float).values

                if np.any(y_raw <= 0):
                    prediction = last_value
                else:
                    # Day-offsets from the first date in the window
                    first_date_in_window = window["date"].iloc[0]
                    x = (
                        (window["date"] - first_date_in_window)
                        .dt.days.astype(float)
                        .values
                    )

                    try:
                        # Fit y = a + b * x
                        coeffs = np.polyfit(x, y_raw, 1)
                        slope = coeffs[0]
                        intercept = coeffs[1]

                        if not (np.isfinite(slope) and np.isfinite(intercept)):
                            raise ValueError("Non-finite coefficients")

                        if slope > 0:
                            x_target = (target_end_date - first_date_in_window).days
                            pred_trend = intercept + slope * x_target
                            pred_trend = max(0.0, pred_trend)

                            if not np.isfinite(pred_trend):
                                prediction = last_value
                            else:
                                # Compute R2 of the linear fit
                                predicted = intercept + slope * x
                                ss_res = np.sum((y_raw - predicted) ** 2)
                                ss_tot = np.sum((y_raw - np.mean(y_raw)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0  # trivial case: all values identical

                                # Clamp R2 to [0, 1] for safety
                                r2 = max(0.0, min(1.0, r2))

                                # Blend weight: 0.3 to 0.7
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_trend + (1.0 - w) * last_value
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
