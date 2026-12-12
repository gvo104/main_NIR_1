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

sample_id: n036. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d000", "hypothesis": "Peak-to-peak ratio is a noisy single-point estimator of inter-season intensity change. Using the median of all point-wise ratios at matching calendar positions between current and prior seasons provides a more robust scaling factor, reducing variance in the long-lag prediction. Expected effect: lower MAE on the 7 long-lag origins where peak noise or asymmetric seasonal shapes distort the peak ratio.", "implementation_instructions": "Keep the short-lag branch (lag_days <= 28) identical to the parent. For the long-lag branch (lag_days > 28):\n1. Determine baseline as before (10th percentile, or 50 if n<20).\n2. Identify current season: contiguous block from the end where values > baseline. Record its dates and values.\n3. Identify prior season: scan backward past off-season values to find the next contiguous block where values > baseline. Record its dates and values.\n4. For each date in the current season, find the nearest prior-season observation within 7 days (by calendar date). If found, compute ratio_i = current_value_i / prior_value_i (only if prior_value_i > 0).\n5. If at least 3 valid ratios exist: median_ratio = median of all valid ratios, clamped to [0.3, 3.0].\n6. Find prior-year target-week value: nearest observation to target_end_date - 364 days within 7 days.\n7. If prior-year value found and median_ratio computed: prediction = prior_year_value * median_ratio.\n8. Fallback if prior-year value not found: prediction = median(current_season_values) * median_ratio.\n9. Fallback if fewer than 3 valid ratios: prediction = prior_year_value (no scaling).\n10. Fallback if no prior-year value and no valid ratios: prediction = median(all_values).\n11. Clamp to [0, inf]. Ensure finite.", "rationale": "The parent's long-lag method increased overall MAE from 479.84 (n007) to 500.19, implying the peak-ratio scaling hurt the 7 long-lag origins by ~102 MAE each. The long_lag case shows 2023-04-29=26 vs 2024-04-27=151, a 6x point-wise ratio, while the peak ratio may be very different—indicating the peak is not representative of the overall seasonal intensity shift.", "title": "Median point-wise seasonal ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2023-04-29"], "expected": "Point-wise ratio at April position is 151/26 ≈ 5.8 (clamped to 3.0). With other matching positions likely also >1, median_ratio will be clamped at 3.0. Prediction = 360 * 3.0 = 1080, which exceeds the prior-year value of 360, confirming the branch takes the scaled path with clamping active."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 500.18503401360545. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Weekly CA influenza hospital admissions forecasting with seasonal peak ratio
scaling for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * Fit a linear OLS trend using actual day-offsets.
  * If slope > 0, blend 50/50 with persistence; else use persistence only.
- If lag_days > 28 (long lag):
  * Identify the most recent flu season: scan backward from the last date,
    find the contiguous block where admissions > baseline (10th percentile
    of all values, or 50 if n < 20). Peak = current_peak.
  * Identify the prior season: continue scanning backward past off-season
    values (<= baseline). A gap > 42 days between consecutive observations
    also marks a definitive season boundary. The next contiguous block of
    values > baseline is the prior season. Peak = prior_peak.
  * If both peaks found and prior_peak > 0: ratio = current_peak / prior_peak,
    clamped to [0.5, 2.0].
  * Find the prior-year target-week observation (nearest to target_end_date
    - 364 days within 7 days).
  * If found: prediction = prior_year_value * ratio.
  * Fallback: if prior-year value not found within 7 days, use median * ratio.
  * If peaks cannot be determined (insufficient history), fall back to
    prior-year value or median (parent's original logic).

Applicability: Flu season intensity shows partial year-to-year persistence.
Scaling the prior-year target-week value by the ratio of the most recent
season's peak to the prior season's peak adjusts for inter-season intensity
changes, improving the 7 long-lag origins where a single prior-year point
ignores seasonal magnitude shifts.

Deviation: Since the data has no gaps > 7 days (confirmed by the problem
statement), the gap > 42 days condition serves as a safeguard but the
primary season boundary detection relies on values dropping below baseline.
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
            # Long lag: seasonal peak ratio scaling
            values = df["admissions"].values.astype(float)
            dates = df["date"].values

            # Determine baseline
            if n < 20:
                baseline = 50.0
            else:
                baseline = float(np.percentile(values, 10))

            # Step 1: Find current season (contiguous block from end where values > baseline)
            current_start = n - 1
            while current_start > 0 and values[current_start] > baseline:
                current_start -= 1
            # If values[current_start] > baseline, the block extends to index 0
            if current_start == 0 and values[0] > baseline:
                current_block_start = 0
            else:
                current_block_start = current_start + 1

            current_peak = float(np.max(values[current_block_start:]))

            # Step 2: Find prior season
            prior_peak = None
            i = (
                current_block_start - 1
            )  # Start scanning from just before current season

            # Skip off-season values (<= baseline), checking for gap > 42 days
            while i >= 0:
                if i < n - 1:
                    gap_days = (
                        pd.Timestamp(dates[i + 1]) - pd.Timestamp(dates[i])
                    ).days
                    if gap_days > 42:
                        # Definitive season boundary; prior season must be before this gap
                        # Look for a block of values > baseline at indices 0..i
                        j = i
                        while j >= 0 and values[j] <= baseline:
                            j -= 1
                        if j >= 0:
                            prior_end = j
                            prior_start = j
                            while prior_start > 0 and values[prior_start] > baseline:
                                prior_start -= 1
                            prior_peak = float(
                                np.max(values[prior_start : prior_end + 1])
                            )
                        break
                if values[i] <= baseline:
                    i -= 1
                else:
                    # Found the end of the prior season
                    prior_end = i
                    prior_start = i
                    while prior_start > 0 and values[prior_start] > baseline:
                        prior_start -= 1
                    prior_peak = float(np.max(values[prior_start : prior_end + 1]))
                    break

            # Step 3: Compute ratio if both peaks available
            ratio = None
            if prior_peak is not None and prior_peak > 0:
                ratio = current_peak / prior_peak
                ratio = max(0.5, min(2.0, ratio))

            # Step 4: Find prior-year target-week observation
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prior_year_value = float(df["admissions"].iloc[min_diff_pos])
                if ratio is not None:
                    prediction = prior_year_value * ratio
                else:
                    prediction = prior_year_value
            else:
                # Fallback: median * ratio, or just median if no ratio
                median_val = float(np.median(values))
                if ratio is not None:
                    prediction = median_val * ratio
                else:
                    prediction = median_val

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
