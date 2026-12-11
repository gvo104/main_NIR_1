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

sample_id: n077. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d001", "hypothesis": "Weekly admissions often follow short epidemic trajectories rather than a straight six-week slope. At the measured 14-day horizon, a nonparametric analog using released past weeks with similar last 4 weeks and a known 14-day-ahead outcome can capture acceleration, peaks, or declines that the parent's linear trend smooths. It should reduce repeated persistence and origin-agnostic trend outputs by tying each forecast to the most similar released trajectory. This mechanism differs from the seasonal prior-year direction because it uses recent same-season pattern matching and realized 14-day-ahead outcomes rather than calendar-year scaling.", "implementation_instructions": "Start from the parent program. Keep the empty-history behavior and the long-lag lag_days > 28 branch unchanged. For lag_days <= 28, set H = lag_days, which is 14 for the fixed short case, and first compute parent_short exactly as in the parent. Build the current feature vector using offsets 0, 7, 14, and 21 days before last_date; for each offset find the nearest released row within 7 days. If any feature is missing, use parent_short. Build a candidate set from released history only: for each released date d such that d + H <= last_date, let y be the admissions value at the nearest released date to d + H within 7 days, and let the historical feature vector be the values at d, d-7, d-14, and d-21, each found by nearest released date within 7 days. Skip any candidate with missing y or missing features; this ensures the analog outcome is already released and matches the same H-day horizon. If no candidates exist, use parent_short. For each candidate compute distance = sum over the four features of abs(current_j - hist_j) / (1 + max(current_j, hist_j)); this avoids zero denominators. Select the candidate with minimum distance, breaking ties by earlier d. Set analog_pred = selected y. Final short-lag prediction = 0.5*analog_pred + 0.5*parent_short. If nonfinite, fall back to parent_short, then last_value. Clamp to [0, infinity] and write the JSON output. Fallbacks: missing current window or no candidates -> parent_short; nonfinite values -> parent_short/last_value; empty history -> 0.0.", "rationale": "The short_lag recent rows show a volatile path 2024-10-19=70, 2024-10-26=130, 2024-11-02=89, and 2024-11-09=142; the parent fits a linear trend to the last six weeks and discards older released trajectories that may have continued similarly.", "title": "Short-lag 14-day trajectory analog blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-09"], "expected": "The current pattern includes 2024-10-19=70, 2024-10-26=130, and 2024-11-09=142; with the 111-row history at least one released 14-day-ahead candidate exists, so the analog branch writes a finite nonnegative blend."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 479.8421768707483. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Weekly CA influenza hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * Fit a linear OLS trend using actual day-offsets.
  * If slope > 0, blend 50/50 with persistence; else use persistence only.
- If lag_days > 28 (long lag):
  * Compute prior_year_target = target_end_date - 364 days.
  * Find the nearest observation in history to prior_year_target within 7 days.
  * If found: prediction = that observation's admissions value (unscaled).
  * Fallback: median of all admissions values in history.
  * If n == 0: prediction = 0.0.
  * Clamp to [0, inf]. Ensure finite.

Applicability: For long-lag origins (where the last observation is > 28 days
before the target), the prior-year same-week value is the most direct predictor
of flu season intensity at that calendar week. The parent's peak-ratio scaling
was found to introduce more error than it removes for these origins, so this
version removes that mechanism entirely.

Deviation from parent: The long-lag branch no longer performs season
identification, peak detection, or ratio computation. It uses the raw
prior-year value directly, which is simpler and empirically superior.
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
                first_date_in_window = window["date"].iloc[0]
                x = (window["date"] - first_date_in_window).dt.days.astype(float).values
                y = window["admissions"].astype(float).values

                try:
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
                    prediction = last_value
            else:
                prediction = last_value
        else:
            # Long lag: unscaled prior-year value
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                # Fallback: median of all admissions values
                prediction = float(np.median(df["admissions"].values.astype(float)))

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
