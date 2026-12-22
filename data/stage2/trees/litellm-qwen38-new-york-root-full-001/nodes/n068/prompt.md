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

sample_id: n068. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d000", "hypothesis": "The single-point ratio last/p_last has high variance when the prior-year value at p_last is atypical. Using the median of 3-4 weekly ratios reduces this variance, improving MAE on the 28 short-lag origins where the ratio mechanism dominates the score.", "implementation_instructions": "1. Read task.json and history.csv; filter to date <= issue_date.\n2. Compute lag = (target_end_date - last_date).days.\n3. If lag <= 21:\n   a. Find p_target: observation closest to (target_end_date - 364d) within 7 days. If not found, prediction = last (persistence fallback).\n   b. For each offset in [0, 7, 14, 21] days:\n      - week_date = last_date - offset\n      - Find obs_i: value at week_date (closest within 3 days). If not found, skip.\n      - Find p_obs_i: value at (week_date - 364d) (closest within 7 days). If not found or <= 0, skip.\n      - ratio_i = obs_i / p_obs_i\n   c. If >= 2 valid ratios: median_ratio = median(ratios); clip to [0.1, 10.0]; prediction = p_target * median_ratio.\n   d. If < 2 valid ratios: fall back to parent's single-ratio: if p_last found and > 0, prediction = p_target * clip(last/p_last, 0.1, 10); else prediction = last.\n4. If lag > 21: plain seasonal naive (p_target if found, else median of all admissions).\n5. Clamp to nonnegative; replace nonfinite with 0.\nFallback: zero denominators handled by skipping that week's ratio. If no prior-year data at all, use persistence.", "rationale": "The parent computes one ratio from one prior-year data point. The history has 83-138 rows, so prior-year counterparts for the last 3-4 weeks are typically available. A single noisy or anomalous prior-year week (e.g., a reporting gap producing an unusually low p_last) distorts the ratio and the entire prediction.", "title": "Multi-week median ratio for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "p_target=178 (from 2023-11-25); ratio set includes 55/88=0.625 from the (2024-11-09, 2023-11-11) pair; if only 1 valid ratio, prediction=178*0.625=111.25 matching parent; if 2+ ratios, prediction=178*median(ratios) clipped to [17.8,1780]"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.0398536576485. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio scaling for short lags.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21:
     a. Find p_target = observation closest to (target_end_date - 364 days) within 7-day window.
     b. Find p_last = observation closest to (last_date - 364 days) within 7-day window.
     c. If both found and p_last > 0: ratio = last / p_last, clip to [0.1, 10.0],
        prediction = p_target * ratio.
     d. If p_last not found or <= 0: prediction = last (persistence fallback).
     e. If p_target not found: prediction = last (persistence fallback).
  4. If lag > 21: prediction = p_target (plain seasonal naive).
     If p_target not found: fallback to median of all admissions.
  5. Clamp to nonnegative; replace nonfinite with 0.

Rationale:
  For short lags (<= 21 days), the last observation and its prior-year counterpart
  are in the same seasonal phase, making the ratio last/p_last a reliable estimate
  of the current season's relative intensity. Scaling the prior-year target by this
  ratio captures both the seasonal trajectory and the current season's intensity,
  using information (seasonal shape) that pure persistence discards.
  For long lags (> 21 days), the ratio between last and p_last is unreliable due to
  potential seasonal change over the gap (up to 203 days), so we use plain seasonal
  naive (prior-year same-week value) without ratio correction.

Control trace:
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 <= 21.
  p_target: closest to 2023-11-25 -> found with value 178.
  p_last: closest to 2023-11-11 -> found with value 88.
  ratio = 55/88 = 0.625, clipped to [0.1, 10.0] -> 0.625.
  prediction = 178 * 0.625 = 111.25.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, history_values, target_date, max_days=7):
    """Find the value in history closest to target_date within max_days.

    Returns (found: bool, value: float or None).
    """
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return False, None
    idx = diffs[mask].idxmin()
    return True, float(history_values.loc[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter to observations published by issue_date
    history = history[history["date"] <= issue_date].copy()

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        last = float(history.loc[history["date"].idxmax(), "admissions"])
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: seasonal ratio scaling
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date
            )

            if not found_target:
                # Fallback: persistence
                prediction = last
            else:
                p_last_date = last_date - pd.Timedelta(days=364)
                found_last, p_last = find_closest(
                    history["date"], history["admissions"], p_last_date
                )

                if found_last and p_last > 0:
                    ratio = last / p_last
                    ratio = min(10.0, max(0.1, ratio))
                    prediction = p_target * ratio
                else:
                    # Fallback: persistence
                    prediction = last
        else:
            # Long-lag branch: plain seasonal naive
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date
            )

            if not found_target:
                # Fallback: median of all observations
                prediction = float(history["admissions"].median())
            else:
                prediction = p_target

    # Clamp to nonnegative and ensure finite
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
