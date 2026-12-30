# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "For long-lag origins (lag>28d), a 50/50 additive blend of last_value and the prior-year target-week value captures the seasonal shift without the extreme amplification of a multiplicative ratio. For short-lag origins (lag<=28d), pure persistence is optimal. Expected to reduce MAE below 407.74 by improving the 7 long-lag origins without degrading the 28 short-lag origins.", "implementation_instructions": "1. Read ./input/history.csv and ./input/task.json. Parse dates, coerce admissions to float, sort by date, drop non-finite rows. 2. If history is empty, write prediction=0. 3. Compute last_date and last_value from the final row. 4. Compute lag_days = (target_end_date - last_date).days. 5. If lag_days <= 28: prediction = last_value. 6. If lag_days > 28: compute candidate_date = target_end_date - 365 days. Find the history row with date closest to candidate_date (ties broken by earlier date). Let v_prior_target be its admissions value. If found and finite: prediction = 0.5 * last_value + 0.5 * v_prior_target. If not found: prediction = last_value (fallback). 7. Clip prediction to max(0, prediction). Ensure finite; if not, set to 0. 8. Write {\"prediction\": prediction} to ./working/prediction.json. No training, no randomness, runtime is trivial.", "rationale": "The parent's capped multiplicative ratio achieves MAE 422.95, which is worse than the persistence baseline of 407.74. Since 28/35 origins have lag=14d (where the ratio is approximately 1, making the forecast equal to persistence), the net degradation must come from the 7 long-lag origins where the ratio over- or under-amplifies. An additive blend is bounded between its two components, eliminating the tail risk of extreme predictions.", "title": "Lag-gated additive seasonal blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-20"], "expected": "Enters long-lag branch (lag=203>28). v_prior_target = 652 (from 2023-11-18, nearest to 2023-11-16). prediction = 0.5*266 + 0.5*652 = 459.0"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 422.9540575954665. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Capped seasonal ratio forecast for weekly Florida influenza hospital admissions.

Mechanism: The forecast is the last observed value multiplied by a seasonal ratio
computed from prior-year data, with the ratio capped at 3.0 to limit overestimation
in long-lag origins where the gap between last observation and target spans an entire
season.

- ratio = v_prior_target / v_prior_last
  where v_prior_target is the admissions value at the history date closest to
  (target_end_date - 365 days), and v_prior_last is the admissions value at the
  history date closest to (last_obs_date - 365 days).
- prediction = last_value * ratio (ratio clamped to [0.1, 3.0], prediction clipped to >= 0)

Deviation from parent: The upper ratio clamp is reduced from 10.0 to 3.0. In long-lag
origins (e.g., last observation in April, target in November), the raw ratio can reach
~4.76, implying the target week is nearly 5x the spring level. Capping at 3.0 limits
maximum amplification while leaving short-lag origins (ratio near 1) essentially unchanged.

Fallback: If v_prior_last is zero or either prior-year reference is not found,
prediction = last_value (persistence).

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def find_nearest_value(df, candidate_date):
    """Find the admissions value from the row with date closest to candidate_date.
    Ties broken by earlier date. Returns None if df is empty."""
    if df.empty:
        return None
    distances = (df["date"] - candidate_date).abs()
    min_dist = distances.min()
    candidates = df[distances == min_dist]
    best_row = candidates.sort_values("date").iloc[0]
    return float(best_row["admissions"])


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop non-finite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Get last observation
            last_row = df.iloc[-1]
            last_date = last_row["date"]
            last_value = float(last_row["admissions"])

            # Compute candidate dates (prior-year equivalents)
            candidate_t = target_end_date - pd.Timedelta(days=365)
            candidate_l = last_date - pd.Timedelta(days=365)

            # Find prior-year values
            v_prior_target = find_nearest_value(df, candidate_t)
            v_prior_last = find_nearest_value(df, candidate_l)

            # Apply ratio mechanism
            if (
                v_prior_last is not None
                and v_prior_target is not None
                and v_prior_last > 0
            ):
                ratio = v_prior_target / v_prior_last
                # Clamp ratio to [0.1, 3.0]
                ratio = max(0.1, min(3.0, ratio))
                prediction = last_value * ratio
            else:
                # Fallback: persistence
                prediction = last_value

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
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
