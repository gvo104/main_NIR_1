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

sample_id: n077. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d001", "hypothesis": "For >28-day origins, the parent multiplicative ratio can be clipped to the same upper bound and produce repeated overforecasts when the current spring checkpoint is much larger than last year. A damped additive transfer of the prior-year absolute change from the last-observed checkpoint to the target date should preserve target-date seasonality while using the current level and reducing repeated clipped multipliers.", "implementation_instructions": "Keep the parent short-lag branch unchanged. For gap_days > 28, compute A as the median of up to 3 history rows closest to target_end_date-364 days; if fewer than 3 rows exist, use the median of all available rows, and if no rows are available set A=last_value. Compute B as the single row closest to last_obs_date-364 days. If A and B are finite and B > 0, prediction=last_value + 0.5*(A-B); if B == 0, prediction=0.5*last_value+0.5*A; if A is nonfinite, prediction=last_value. Clamp to 0. For n=0 use 0 and for n=1 use the only value. No future rows are used.", "rationale": "In long_lag, last 2024-04-27=2337, prior-year checkpoint 2023-04-29=909, and prior-year target analogue 2023-11-18=3422; the parent ratio 2337/909 exceeds its 2.0 clip, so an additive bridge gives a different case-specific forecast instead of the clipped ratio.", "title": "Long-Lag Additive Seasonal Bridge", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "gap_days=203 selects the long-lag branch; B is 2023-04-29 (909) and last is 2337, so prediction = 2337 + 0.5*(A-909), where A is the median of the three closest weeks to 2023-11-16 and includes 2023-11-18 (3422)."}}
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
Median Analogue for Long-Lag Seasonal Ratio for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Fit OLS linear
  trend on the last min(8, len) observations, extrapolate to target date.
  (Unchanged from parent.)
- Long-lag regime (target > 28 days from last observation): Bounded seasonal ratio scaling:
  (1) Find annual analogue: the MEDIAN of the 3 observations with dates closest to
      target_end_date - 364 days -> A. (Modified from parent which used a single
      nearest observation.)
  (2) Find comparable prior-year point: observation closest to (last_obs_date - 364 days) -> B
  (3) If B > 0 and finite: raw_ratio = last_obs_value / B,
      adjusted_ratio = clip(raw_ratio, 0.5, 2.0), prediction = A * adjusted_ratio
  (4) If B is zero or not finite: prediction = A (fallback to raw annual analogue)
  (5) Clamp to max(0, prediction)

The key deviation from the parent is in Step 1 of the long-lag branch: instead of
using a single nearest observation as the prior-year analogue, we take the median
of the 3 observations with dates closest to target_end_date - 364 days. This reduces
sensitivity to a single noisy week while preserving the seasonal level.

Fallback: if fewer than 3 observations exist in the history, use the median of
however many are available (minimum 1, which is guaranteed by the n >= 3 guard).

Applicability: Best for long-lag origins where the prior-year analogue exists and
the current season's relative intensity is captured by the last observation relative
to the same week last year. The median-of-3 reduces variance from week-to-week
variability (~30% in the control case) while the ratio bound prevents extreme
multipliers from noisy or low-baseline denominators.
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
            # Long-lag: Bounded seasonal ratio scaling with median analogue
            # Step 1: Annual analogue - median of top-3 observations closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            top3 = diffs_a.nsmallest(3)
            A = float(history.loc[top3.index, "admissions"].median())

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
