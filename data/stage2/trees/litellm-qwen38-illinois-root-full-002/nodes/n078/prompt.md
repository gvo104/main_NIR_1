# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n078. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d000", "hypothesis": "The parent's linear trend fit on 2-4 individual point ratios overfits to weekly noise, causing the extrapolated ratio to deviate from the true year-over-year level shift. A sum-based ratio over the last 4 weeks averages out weekly noise while capturing the overall level difference between seasons, producing a more stable multiplier for the annual analogue.", "implementation_instructions": "1. Load history.csv and task.json. Parse target_end_date. Sort by date. 2. If len(series) < 8, output 0. 3. Compute lag_days = (target_end_date - last_obs_date).days. 4. If lag_days <= 30 (short-lag): (a) Take last min(4, n) observations. (b) For each, find the observation nearest to (date - 365 days) in the full history. (c) sum_current = sum of the last 4 obs values. (d) sum_last_year = sum of the 4 corresponding last-year values. (e) If sum_last_year < 10, fall back to persistence (last_obs_value). (f) shape_ratio = sum_current / sum_last_year. (g) analogue = observation nearest to (target_end_date - 365 days). (h) prediction = shape_ratio * analogue. (i) Clip prediction to [0, 5.0 * analogue]. 5. If lag_days > 30 (long-lag): use parent's windowed annual analogue (mean of obs within +/-14 days of target-365; fallback to nearest single obs if window empty). 6. Floor at 0, ensure finite. Fallback: if history < 8 rows, output 0. If get_indexer returns -1 for any lookup, skip that point; if all skipped, use persistence.", "rationale": "The parent (n038, MAE 315.73) regressed from n018 (MAE 252.14) which used a simpler ratio approach. The trend extrapolation on very few data points (2-4 ratios) amplifies noise, especially when denominators are small. The 28 short-lag origins dominate the MAE, so stabilizing the ratio estimator for these origins is the highest-leverage change.", "title": "Sum-based shape ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction equals (5+12+27+34)/(sum of 4 obs nearest to 2023-10-19,2023-10-26,2023-11-02,2023-11-09) * (obs nearest to 2023-11-23); since recent sum is 78 and last-year values in that window include 54 (2023-11-11), shape_ratio > 1 and prediction > analogue"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 315.73446237426555. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-extrapolated year-over-year ratio for short-lag, windowed annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag):
  (1) For the last min(4, n) observations, compute ratio_i = value_i / value_nearest(date_i - 365 days).
      Exclude any point where the denominator < 5.
  (2) If fewer than 2 valid ratios, fall back to the parent's single-point ratio
      (last_obs / base_last_year, with persistence fallback if base_last_year < 10).
  (3) Fit a linear regression to the valid ratios (x = sequential week index 0..k-1, y = ratio_i).
  (4) Extrapolate the fitted line to the target week index = (k-1) + lag_days/7.
  (5) If extrapolated ratio < 0, clip to 0.
  (6) Compute analogue as the observation nearest to target_end_date - 365 days.
  (7) prediction = extrapolated_ratio * analogue.
  (8) Apply a soft upper bound: prediction = min(prediction, 3.0 * analogue).
  (9) Floor at 0.
- If lag_days > 30 (long-lag):
  Use the parent's windowed annual analogue (mean of observations within +/-14 days of
  target_end_date - 365). Fallback to nearest single observation if window is empty.

Fallback: if history has fewer than 8 rows, output 0.

Deviations from plan: The target week index is computed as (k-1) + lag_days/7 rather than
simply k, to correctly account for the actual temporal distance between the last observation
and the target date in weeks. The direction's parenthetical "(k, which is 2 weeks after the
last observation for a 14-day lag)" is interpreted as the target being lag_days/7 weeks
beyond the last valid ratio point.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    if len(series) < 8:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        last_obs_value = float(series.iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: trend-extrapolated year-over-year ratio
            n_recent = min(4, len(series))
            recent = series.iloc[-n_recent:]

            # Step 1: Compute valid ratios
            valid_ratios = []
            for i in range(n_recent):
                obs_date = recent.index[i]
                obs_value = float(recent.iloc[i])
                year_ago_target = obs_date - pd.Timedelta(days=365)
                idx = series.index.get_indexer([year_ago_target], method="nearest")[0]
                if idx >= 0:
                    base_value = float(series.iloc[idx])
                    if base_value >= 5:
                        valid_ratios.append(obs_value / base_value)

            if len(valid_ratios) >= 2:
                # Steps 3-4: Fit linear regression and extrapolate
                k = len(valid_ratios)
                x = np.arange(k, dtype=float)
                y = np.array(valid_ratios, dtype=float)

                # Linear regression: y = a + b*x
                coeffs = np.polyfit(x, y, 1)
                b = coeffs[0]
                a = coeffs[1]

                # Target index: (k-1) + lag_days/7
                target_x = (k - 1) + lag_days / 7.0
                extrapolated_ratio = a + b * target_x

                # Step 5: Clip to 0
                extrapolated_ratio = max(0.0, extrapolated_ratio)

                # Step 6: Analogue
                analogue_target = target_end_date - pd.Timedelta(days=365)
                analogue_idx = series.index.get_indexer(
                    [analogue_target], method="nearest"
                )[0]
                analogue = float(series.iloc[analogue_idx])

                # Step 7: Prediction
                prediction = extrapolated_ratio * analogue

                # Step 8: Soft upper bound
                prediction = min(prediction, 3.0 * analogue)

                # Step 9: Floor
                prediction = max(prediction, 0.0)
            else:
                # Step 2: Fallback to parent's single-point ratio
                base_target = last_obs_date - pd.Timedelta(days=365)
                base_idx = series.index.get_indexer([base_target], method="nearest")[0]
                base_last_year = float(series.iloc[base_idx])

                if base_last_year >= 10:
                    ratio = last_obs_value / base_last_year
                    analogue_target = target_end_date - pd.Timedelta(days=365)
                    analogue_idx = series.index.get_indexer(
                        [analogue_target], method="nearest"
                    )[0]
                    analogue = float(series.iloc[analogue_idx])
                    prediction = analogue * ratio
                    # Parent's cap
                    prediction = min(prediction, max(last_obs_value, analogue))
                else:
                    # Persistence fallback
                    prediction = last_obs_value

                prediction = max(prediction, 0.0)
        else:
            # Long-lag: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)
            window_start = analogue_target - pd.Timedelta(days=14)
            window_end = analogue_target + pd.Timedelta(days=14)

            mask = (series.index >= window_start) & (series.index <= window_end)
            windowed = series[mask]

            if len(windowed) > 0:
                prediction = float(windowed.mean())
            else:
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    prediction = float(series.iloc[idx])
                else:
                    prediction = 0.0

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
