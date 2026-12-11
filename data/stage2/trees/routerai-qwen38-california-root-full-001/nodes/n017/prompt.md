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

sample_id: n017. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d001", "hypothesis": "Flu season intensity shows partial year-to-year persistence. Scaling the prior-year target-week value by the ratio of the most recent season's peak to the prior season's peak adjusts for inter-season intensity changes, improving the 7 long-lag origins where a single prior-year point ignores seasonal magnitude shifts.", "implementation_instructions": "Replace the long-lag branch (lag_days > 28) as follows: (1) Identify the most recent flu season in history: scan from the last date backward, find the contiguous block where admissions > baseline (baseline = 10th percentile of all values, or 50 if n < 20). The peak of this block is current_peak. (2) Identify the prior season: continue scanning backward past the gap (any gap > 42 days marks a season boundary). The peak of that block is prior_peak. (3) If both peaks are found and prior_peak > 0: ratio = current_peak / prior_peak, clamped to [0.5, 2.0]. (4) Find the prior-year target-week observation as the parent does (nearest to target_end_date - 364d within 7 days). (5) If found: prediction = prior_year_value * ratio. (6) Fallbacks: if prior-year value not found within 7 days, use median * ratio. If peaks cannot be determined (e.g., insufficient history), use the parent's original logic (prior-year value or median). All other code remains unchanged.", "rationale": "The long_lag case has target_end_date 2024-11-16 with last observation 2024-04-27 (value 151, end-of-season). The prior-year value 2023-11-18 is 360, but if the 2023-24 season peaked higher or lower than 2022-23, the raw prior-year value is miscalibrated.", "title": "Seasonal peak ratio scaling for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "The prior-year value 360 (2023-11-18) is found within 7 days of the 364-day target. The 2023-24 season peak and 2022-23 season peak are both identifiable from the 83-row history, so the ratio branch executes and prediction = 360 * clamped_ratio, which differs from the parent's unadjusted 360 unless the ratio is exactly 1.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 479.8421768707483. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear trend extrapolation blended with persistence for weekly CA influenza
hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * If the window has >= 3 points, fit a linear OLS trend using actual
    day-offsets from the first date in the window as x and admissions as y.
  * Extrapolate the trend line to x_target = (target_end_date - first_date_in_window).days.
  * If the slope b > 0 (upward trend), blend 50/50 with persistence (last value).
  * If b <= 0 (flat or declining), use persistence only to avoid aggressive
    downward extrapolation.
  * If fewer than 3 points in the window, fall back to persistence.
- If lag_days > 28 (long lag):
  * Use the nearest prior-year same-week observation (target_end_date - 364 days)
    within 7 days; if none found, use the overall median.
- Clamp final prediction to [0, inf].

Applicability: Captures upward momentum during the rising phase of influenza
season that pure persistence ignores, while limiting downside risk when the
trend is flat or declining.

Deviation: x-values use actual day-offsets from the window's first date rather
than fixed 0,7,14,... to remain consistent with x_target computed from real
dates, guarding against any irregular spacing.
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
            # Short lag: linear trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                # Use actual day-offsets from the first date in the window
                first_date_in_window = window["date"].iloc[0]
                x = (window["date"] - first_date_in_window).dt.days.astype(float).values
                y = window["admissions"].astype(float).values

                try:
                    # numpy.polyfit returns [b, a] for y = a + b*x
                    coeffs = np.polyfit(x, y, 1)
                    b_slope = coeffs[0]
                    a_intercept = coeffs[1]

                    if not (np.isfinite(b_slope) and np.isfinite(a_intercept)):
                        raise ValueError("Non-finite coefficients")

                    x_target = (target_end_date - first_date_in_window).days
                    trend_pred = a_intercept + b_slope * x_target
                    trend_pred = max(0.0, trend_pred)

                    if b_slope > 0:
                        prediction = 0.5 * trend_pred + 0.5 * last_value
                    else:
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
