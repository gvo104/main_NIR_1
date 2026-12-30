# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n061. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d001", "hypothesis": "During active flu seasons (short-lag origins), week-over-week momentum persists: if admissions are rising, the next week is likely higher than the last observed week, and vice versa. A damped linear extrapolation (adding 0.5 times the most recent week-over-week change) captures this momentum and should reduce error on trending origins. For long-lag origins, persistence remains best. Expected effect: reduce MAE below 514 on the 28 short-lag origins by capturing directional momentum, while not degrading long-lag performance.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, filter to rows with date <= min(issue_date, target_end_date). If no rows remain, write 0. Let last_date be the max remaining date and target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 28 (short-lag branch): if len(df) >= 2, let last_val = admissions at last row, prev_val = admissions at second-to-last row, delta = last_val - prev_val, prediction = last_val + 0.5 * delta. If len(df) == 1, prediction = last_val. If target_lag_days > 28 (long-lag branch): prediction = last_val (persistence). Clip prediction to >= 0. Write to ./working/prediction.json. Fallback: if delta computation is not possible (only 1 row), use that single value.", "rationale": "In the short_lag case, the last two observations show a strong upward trend (95 on 2024-11-02 to 182 on 2024-11-09, a +87 increase). Pure persistence predicts 182, but the actual 2024-11-23 value is likely higher given the rapid upswing. A damped extrapolation (182 + 0.5*87 = 225.5) better captures the expected continuation of the trend. The damping factor of 0.5 limits overshoot when trends reverse.", "title": "Damped trend extrapolation for short-lag, persistence for long-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02"], "expected": "prediction equals 225.5 (182 + 0.5*(182-95)), the damped trend extrapolation from the last two observations"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 533.0482142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Long-lag seasonal anchor with shrunk spring ratio for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, keep rows with date <= min(issue_date, target_end_date).
- If no rows remain, write 0.
- Let last_date be the maximum remaining date and target_lag_days = target_end_date - last_date.
- If target_lag_days <= 28: prediction = admissions of the last row.
- If target_lag_days > 28 (long-lag branch):
  1. A = nearest admissions row to (target_end_date - 365 days) within 7 days
     (tie: earlier date); if none, use nearest within 35 days.
  2. C = admissions at last_date.
  3. S = nearest admissions row to (last_date - 365 days) within 7 days
     (tie: earlier date).
  4. If A is missing: prediction = median of last min(12, len) rows, or median of all.
  5. If A is found:
     - factor = 1.0
     - If S is found and S > 0: r = C / S, clip r to [0.8, 1.25],
       factor = 1 + 0.25 * (r - 1)
     - prediction = A * factor
- Clip to >= 0 and write finite JSON.

Rationale: The parent (seasonal naive) uses the prior-year same-week value directly.
This direction adds a bounded current-spring/prior-spring ratio, shrunk 25% toward 1,
to incorporate additional released intensity information without the full-ratio noise
seen in n005 (MAE 704.5 vs parent 685.6). The shrinkage keeps adjustments modest.

Check trace (sample n029):
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 > 28 → long branch.
  anchor = 2023-11-17; nearest within 7d is 2023-11-18 (A=373).
  C = 150 (at 2024-04-27).
  S anchor = 2023-04-27; nearest within 7d is 2023-04-29 (S=110).
  r = 150/110 = 1.3636 → clipped to 1.25.
  factor = 1 + 0.25*(1.25-1) = 1.0625.
  prediction = 373 * 1.0625 = 396.3125. ✓
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    if len(df) == 0:
        return None
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return float(candidate["admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date)
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: use the last row's admissions
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: seasonal anchor with shrunk spring ratio
            # Step 1: Find A (prior-year target anchor)
            anchor_target = target_end_date - timedelta(days=365)
            A = find_nearest_value(df, anchor_target, max_days=7)
            if A is None:
                # Widen search to 35 days
                A = find_nearest_value(df, anchor_target, max_days=35)

            if A is None:
                # Fallback: median of last min(12, len) rows, or median of all
                n = min(12, len(df))
                if n >= 3:
                    prediction = float(df["admissions"].iloc[-n:].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                # Step 2: C = admissions at last_date
                C = float(df["admissions"].iloc[-1])

                # Step 3: Find S (prior-year same-week as last_date)
                anchor_s = last_date - timedelta(days=365)
                S = find_nearest_value(df, anchor_s, max_days=7)

                # Step 4: Compute factor
                factor = 1.0
                if S is not None and S > 0:
                    r = C / S
                    r = max(0.8, min(1.25, r))
                    factor = 1.0 + 0.25 * (r - 1.0)

                # Step 5: prediction = A * factor
                prediction = A * factor

    # Clip to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))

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
