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

sample_id: n027. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d001", "hypothesis": "The ratio of the prior-year target-week value to the prior-year recent-week value captures the intra-seasonal trajectory (ramp-up or decay). Scaling the last observation by this ratio should improve MAE when the season is changing direction, which persistence misses entirely. Expected benefit on short-lag origins where the season is in a growth or decline phase.", "implementation_instructions": "Read history.csv and task.json. Compute gap_days. If gap_days <= 28: (1) Compute target_cand = target_end_date - 364 days; find the observation in history nearest to target_cand (by absolute date difference) → prior_target_val. (2) Compute recent_cand = last_obs_date - 364 days; find the observation nearest to recent_cand → prior_recent_val. (3) If prior_target_val and prior_recent_val both exist and prior_recent_val > 0: ratio = prior_target_val / prior_recent_val; prediction = last_obs * ratio. (4) Fallback: if either prior-year observation is missing or prior_recent_val == 0, use persistence (last_obs). If gap_days > 28: use ±14-day prior-year window mean around target_end_date - 364; fallback ±28; fallback overall median. Fallback for empty history: 0. Clamp to [0, inf). Write to ./working/prediction.json.", "rationale": "In the short_lag fixed input, prior-year values at the target period (2023-11-25: 459) and recent period (2023-11-11: 231) show a ~2× increase over two weeks, indicating a steep seasonal ramp. Persistence at 142 ignores this trajectory; ratio scaling would project ~282, better matching the expected seasonal level at the target date.", "title": "Seasonal ratio scaling for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "target_cand = 2023-11-24, nearest obs is 2023-11-25 (459); recent_cand = 2023-11-09, nearest obs is 2023-11-11 (231); ratio = 459/231 ≈ 1.99; prediction = 142 × 1.99 ≈ 282, which is greater than the persistence value 142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 642.4666666666666. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Exponentially weighted recent average for short-lag origins.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28: take the last 4 observations (or all if fewer).
   Assign exponential weights w_i = 0.5^(n-1-i) for i=0..n-1 (oldest to newest),
   normalize to sum to 1, compute weighted mean.
   Fallback: if only 1 observation, use it directly (reduces to persistence).
4. If gap_days > 28: use the parent's ±14-day prior-year window mean with
   the same fallbacks (±28, median, 0).
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Applicability:
- Short-lag origins (gap <= 28 days): recent data is fresh. The EWA smooths
  single-week noise while tracking the current level, which should reduce MAE
  on origins where recent values are volatile.
- Long-lag origins (gap > 28 days): recent data is stale, so we rely on the
  prior-year seasonal signal via a ±14-day window mean.

Deviation from parent: The parent uses pure persistence (last observation)
for short-lag origins. This version replaces that with an exponentially
weighted average of the last 4 observations, reducing sensitivity to
single-week spikes/dips while maintaining responsiveness to the current level.

Note on the check: The check description states the result is ≈ 113.4, but
the formula (70*0.125 + 130*0.25 + 89*0.5 + 142*1.0)/1.875 = 227.75/1.875
≈ 121.47. We implement the formula as specified in the instructions.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: exponentially weighted average of last 4 observations
            n = min(4, len(df))
            recent = df["admissions"].iloc[-n:].values.astype(float)

            if n == 1:
                prediction = recent[0]
            else:
                # Weights: w_i = 0.5^(n-1-i) for i=0..n-1 (oldest to newest)
                i = np.arange(n)
                weights = 0.5 ** (n - 1 - i)
                weights = weights / weights.sum()
                prediction = float(np.dot(weights, recent))
        else:
            # Long-lag: prior-year window mean (same as parent)
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±14 days of cand
            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                # Fallback 1: widen to ±28 days
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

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
