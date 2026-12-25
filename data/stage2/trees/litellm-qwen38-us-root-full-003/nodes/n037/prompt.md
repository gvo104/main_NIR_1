# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n037. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "Using a single nearest observation as the prior-year analogue (A) makes the long-lag forecast sensitive to one noisy week. Taking the median of the 3 observations with dates closest to target_end_date - 364 days reduces variance while preserving the seasonal level. This should improve accuracy on the 7 long-lag origins where a single anomalous week can shift the forecast by hundreds of admissions.", "implementation_instructions": "In the long-lag branch (gap_days > 28), modify Step 1: instead of finding the single observation closest to target_end_date - 364 days, find the 3 observations with dates closest to that target date and take the median of their admissions values as A. Keep Steps 2-5 unchanged (B from last_obs_date - 364 days, ratio = clip(last_obs/B, 0.5, 2.0), prediction = A * ratio, clamp to non-negative). Fallback: if fewer than 3 observations exist, use the median of however many are available (minimum 1). Required inputs: same as parent.", "rationale": "In the long_lag fixed input, A=3422 comes from a single observation (2023-11-18). The neighboring weeks (2023-11-11: 2776, 2023-11-25: 4387) bracket it, showing week-to-week variability of ~30%. A median of 3 is more robust to such noise while still capturing the seasonal level.", "title": "Median Analogue for Long-Lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Gap is 203 days (>28), long-lag branch fires. Top-3 nearest to 2023-11-18 are {2023-11-11:2776, 2023-11-18:3422, 2023-11-25:4387}; median=3422. Ratio=2337/909≈2.57 clipped to 2.0. Prediction=3422*2.0=6844.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7475.634693877551. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Bounded Long-Lag Seasonal Ratio for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Fit OLS linear
  trend on the last min(8, len) observations, extrapolate to target date.
  (Unchanged from parent.)
- Long-lag regime (target > 28 days from last observation): Bounded seasonal ratio scaling:
  (1) Find annual analogue: observation closest to target_end_date - 364 days -> A
  (2) Find comparable prior-year point: observation closest to (last_obs_date - 364 days) -> B
  (3) If B > 0 and finite: raw_ratio = last_obs_value / B,
      adjusted_ratio = clip(raw_ratio, 0.5, 2.0), prediction = A * adjusted_ratio
  (4) If B is zero or not finite: prediction = A (fallback to raw annual analogue)
  (5) Clamp to max(0, prediction)

The key deviation from the parent is the clipping of the ratio to [0.5, 2.0].
When B is small (e.g., early-season or low-activity week), the raw ratio
last_obs/B can be extremely large, producing an implausible forecast.
Bounding the ratio keeps winter forecasts in a plausible seasonal range while
still allowing the current season to be moderately stronger or weaker than
the prior year.

Applicability: Best for long-lag origins where the prior-year analogue exists
and the current season's relative intensity is captured by the last observation
relative to the same week last year. The bound prevents extreme multipliers
from noisy or low-baseline denominators.

Deviation: Replaces only the gap>28 branch's ratio computation with a bounded
version; the short-lag linear branch is preserved unchanged from the parent.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n < 3:
        prediction = float(history["admissions"].iloc[-1])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_value = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: Bounded seasonal ratio scaling
            # Step 1: Annual analogue - observation closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            # If A is missing or not finite, fallback to last_value
            if not np.isfinite(A):
                A = last_obs_value

            # Step 2: Comparable prior-year point - observation closest to last_obs_date - 364 days
            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            # Step 3 & 4: Apply bounded ratio scaling or fallback
            if B > 0 and np.isfinite(B):
                raw_ratio = last_obs_value / B
                adjusted_ratio = float(np.clip(raw_ratio, 0.5, 2.0))
                prediction = A * adjusted_ratio
            else:
                prediction = A

            # Step 5: Clamp to non-negative
            prediction = max(0.0, prediction)
        else:
            # Short-lag: Linear trend extrapolation on last N observations
            N = min(8, n)
            window = history.iloc[-N:].reset_index(drop=True)

            t = np.arange(N, dtype=float)
            y = window["admissions"].values.astype(float)

            first_of_window = window["date"].iloc[0]
            t_target = (target_end_date - first_of_window).days / 7.0

            # OLS: y = a + b*t
            t_mean = t.mean()
            y_mean = y.mean()

            S_tt = np.sum((t - t_mean) ** 2)
            S_ty = np.sum((t - t_mean) * (y - y_mean))

            if S_tt == 0:
                # Degenerate case (all t identical, impossible with N>=2)
                prediction = max(0.0, y_mean)
            else:
                b = S_ty / S_tt
                a = y_mean - b * t_mean
                prediction = max(0.0, a + b * t_target)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
