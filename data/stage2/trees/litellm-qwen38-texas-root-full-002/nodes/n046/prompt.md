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

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "The 3-week mean ratio (parent) dilutes trend signals during surges and declines, causing systematic under-forecasting during uptrends. The single-week ratio (n010) scored 339.18 vs parent's 403.53, confirming less smoothing is better for this volatile weekly series. Expected MAE improvement of ~64 points on the 28 short-lag origins.", "implementation_instructions": "In the short-lag branch (target_lag_days <= 28), change W from min(3, len(df)) to W=1. This means: recent_value = last_value (single most recent observation). Compute anchor_last = last_date - 365 days, find nearest row within 7 days -> py_recent. Compute anchor_target = target_end_date - 365 days, find nearest row within 7 days -> py_target. If py_recent is not None and py_recent > 0 and py_target is not None: prediction = py_target * (recent_value / py_recent). Fallback: if any prerequisite fails (missing prior-year value, zero denominator), prediction = last_value (persistence). Keep the long-lag branch unchanged. Clip to nonnegative.", "rationale": "Ancestor n010 (single-week ratio) achieved MAE 339.18, while the parent n022 (3-week mean ratio) regressed to 403.53. In the short_lag case, the recent values show a sharp surge (2→79→46→63→95→182); the 3-week mean (113.3) understates the current level relative to the prior-year ratio, while the single-week value (182) captures the surge.", "title": "Revert short-lag to single-week seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Short-lag branch taken (lag=14<=28). With W=1: recent_value=182 (2024-11-09), py_recent=427 (2023-11-11, 2 days from anchor 2023-11-09), py_target=534 (2023-11-25, 2 days from anchor 2023-11-23). prediction = 534*(182/427) ≈ 227.6."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 403.5281035287335. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-week seasonal ratio for short lag, prior-year seasonal for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short-lag branch):
  (1) W = min(3, len(df)). Compute recent_mean = mean of last W admissions.
  (2) For each of the last W dates d_i, compute anchor_i = d_i - 365 days.
      Find the nearest row within 7 days; collect values into py_recent_vals.
  (3) If all W prior-year values are found and all > 0:
      py_recent_mean = mean(py_recent_vals).
  (4) Compute anchor_target = target_end_date - 365. Find nearest row within 7 days -> py_target.
  (5) If py_target is not None and py_recent_mean > 0:
      prediction = py_target * (recent_mean / py_recent_mean).
  (6) Fallback: if any prerequisite fails (missing prior-year values, zero denominator),
      prediction = last_value (persistence).

- If the gap exceeds 28 days (long-lag branch):
  Nearest prior-year within 7 days of target-365, else median of last 12,
  else median of all.

- Output is clipped to be nonnegative.

Applicability: The 3-week mean ratio is more robust than single-week ratio,
reducing sensitivity to individual noisy observations (e.g., anomalously low
values during early-season weeks with high week-to-week variance). This
should lower MAE on the 28 short-lag origins by producing a more stable
ratio estimate.

Deviation from parent: Replaced single-week seasonal ratio in the short-lag
branch with a 3-week mean seasonal ratio, per planner direction n010-d000.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the admissions value from the row closest to anchor_date within max_days.
    Ties broken by earlier date. Returns None if no row within max_days."""
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Multi-week seasonal ratio for short lag
            W = min(3, len(df))
            recent_values = df["admissions"].iloc[-W:]
            recent_mean = recent_values.mean()

            # Find prior-year values for each of the last W dates
            py_recent_vals = []
            for i in range(W):
                d_i = df["date"].iloc[-(W - i)]
                anchor_i = d_i - timedelta(days=365)
                val = find_nearest_value(df, anchor_i, max_days=7)
                if val is not None:
                    py_recent_vals.append(val)

            # Find prior-year value for target
            anchor_target = target_end_date - timedelta(days=365)
            py_target = find_nearest_value(df, anchor_target, max_days=7)

            if (
                len(py_recent_vals) == W
                and all(v > 0 for v in py_recent_vals)
                and py_target is not None
            ):
                py_recent_mean = sum(py_recent_vals) / len(py_recent_vals)
                if py_recent_mean > 0:
                    prediction = py_target * (recent_mean / py_recent_mean)
                else:
                    prediction = last_value
            else:
                # Fallback: persistence
                prediction = last_value
        else:
            # Long-lag logic
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=7):
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                n = min(12, len(df))
                prediction = df["admissions"].iloc[-n:].median()

    # Clip to nonnegative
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
