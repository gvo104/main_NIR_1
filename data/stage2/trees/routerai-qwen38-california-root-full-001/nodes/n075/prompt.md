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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "For the 28 short-lag origins, the prior-year target week scaled by the median of the last 4 recent-to-prior-year weekly ratios should outperform the 6-week additive trend when recent values are noisy but seasonally informative. Expected benefit is concentrated on the short-lag origins that dominate the MAE.", "implementation_instructions": "Standalone program: read ./input/task.json and ./input/history.csv; sort by date; write ./working/prediction.json. If n=0 predict 0. Compute last_date, last_value, lag=(target_end_date-last_date).days. If lag<=28: target_prior=target_end_date-364 days. Anchor: exact history date if present; else interpolate between nearest before/after within 42 days; else nearest overall; else last_value. Ratios: for the last min(4,n) rows, ref=row_date-364 days; find a history date within 7 days of ref; if matched prior value>0 add row_value/prior_value. If any ratios exist, ratio=median clamped to [0.5,2.0]; else ratio=1. seasonal=anchor*ratio; prediction=0.5*last_value+0.5*seasonal. If lag>28 retain a parent-style long branch: compute baseline=50 if n<20 else 10th percentile, current/prior contiguous blocks above baseline, matched point ratios with zero denominators skipped, median ratio clamped to [0.5,2.0], prior-year target nearest within 7 days of target_end_date-364 days, prediction=prior_year_value*ratio with fallbacks prior_year_value, median current block*ratio, median all values, 0. Clip all predictions to [0,10000]; nonfinite to 0. Deterministic and fast.", "rationale": "The short_lag fixed input contains exact 364-day pairs 2024-11-23 to 2023-11-25=459 and 2024-11-09 to 2023-11-11=231, providing a local seasonal ratio and target anchor that the parent short-lag trend discards.", "title": "Seasonal-ratio short-lag nowcast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "lag=14 enters the <=28 branch; exact 364-day pairs 2024-11-23 to 2023-11-25=459 and 2024-11-09 to 2023-11-11=231 make the seasonal-ratio path active, so the forecast is positive and not equal to persistence 142."}}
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
Weekly CA influenza hospital admissions forecasting with median point-wise
seasonal ratio scaling for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * Fit a linear OLS trend using actual day-offsets.
  * If slope > 0, blend 50/50 with persistence; else use persistence only.
- If lag_days > 28 (long lag):
  * Determine baseline (10th percentile, or 50 if n < 20).
  * Identify current season: contiguous block from the end where values > baseline.
  * Identify prior season: scan backward past off-season values to find the next
    contiguous block where values > baseline.
  * For each date in the current season, find the nearest prior-season observation
    within 7 days of (current_date - 364 days). Compute point-wise ratios.
  * If at least 3 valid ratios: median_ratio = median, clamped to [0.3, 3.0].
  * Find prior-year target-week value (nearest to target_end_date - 364 days within 7 days).
  * If found and median_ratio computed: prediction = prior_year_value * median_ratio.
  * Fallbacks: prior-year value alone, median current season * ratio, or median all values.

Applicability: The peak-to-peak ratio is a noisy single-point estimator of inter-season
intensity change. Using the median of all point-wise ratios at matching calendar positions
between current and prior seasons provides a more robust scaling factor, reducing variance
in the long-lag prediction where peak noise or asymmetric seasonal shapes distort the ratio.

Deviation: The "within 7 days" matching is interpreted as within 7 days of the corresponding
calendar position (date - 364 days) in the prior season, since the two seasons are
approximately one year apart in absolute time. This aligns with the check example where
2024-04-27 matches 2023-04-29 (2 days apart in calendar position).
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
            # Long lag: median point-wise seasonal ratio scaling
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
            if current_start == 0 and values[0] > baseline:
                current_block_start = 0
            else:
                current_block_start = current_start + 1

            current_dates = dates[current_block_start:]
            current_values = values[current_block_start:]

            # Step 2: Find prior season
            prior_dates = None
            prior_values = None
            i = current_block_start - 1

            while i >= 0:
                if values[i] <= baseline:
                    i -= 1
                else:
                    # Found the end of the prior season
                    prior_end = i
                    prior_start = i
                    while prior_start > 0 and values[prior_start] > baseline:
                        prior_start -= 1
                    prior_dates = dates[prior_start : prior_end + 1]
                    prior_values = values[prior_start : prior_end + 1]
                    break

            # Step 3: Compute point-wise ratios at matching calendar positions
            ratios = []
            if prior_dates is not None and len(prior_dates) > 0:
                prior_ts = pd.DatetimeIndex(prior_dates)
                for idx in range(len(current_dates)):
                    curr_date = pd.Timestamp(current_dates[idx])
                    curr_val = current_values[idx]
                    # Target date in prior year (364 days = 52 weeks, preserves Saturday)
                    target_prior_date = curr_date - pd.Timedelta(days=364)
                    # Find nearest prior-season observation within 7 days
                    diffs = np.abs((prior_ts - target_prior_date).days)
                    min_diff_idx = int(np.argmin(diffs))
                    min_diff = int(diffs[min_diff_idx])
                    if min_diff <= 7:
                        prior_val = prior_values[min_diff_idx]
                        if prior_val > 0:
                            ratios.append(curr_val / prior_val)

            # Step 4: Compute median ratio
            median_ratio = None
            if len(ratios) >= 3:
                median_ratio = float(np.median(ratios))
                median_ratio = max(0.3, min(3.0, median_ratio))

            # Step 5: Find prior-year target-week value
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            prior_year_value = None
            if min_diff <= pd.Timedelta(days=7):
                prior_year_value = float(df["admissions"].iloc[min_diff_pos])

            # Step 6: Compute prediction with fallbacks
            if prior_year_value is not None and median_ratio is not None:
                prediction = prior_year_value * median_ratio
            elif prior_year_value is not None:
                # Fewer than 3 valid ratios: use prior-year value without scaling
                prediction = prior_year_value
            elif median_ratio is not None:
                # Prior-year value not found: use median of current season * ratio
                prediction = float(np.median(current_values)) * median_ratio
            else:
                # No prior-year value and no valid ratios
                prediction = float(np.median(values))

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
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
