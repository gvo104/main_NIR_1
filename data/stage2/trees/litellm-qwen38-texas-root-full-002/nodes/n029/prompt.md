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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "For target_lag_days > 28, the prior-year same-week value is the primary seasonal signal. A bounded current-spring/prior-spring ratio, shrunk 25% toward 1, uses additional released intensity information without the full-ratio noise seen in n005; it should improve long-lag MAE when the current season is unusually strong or weak.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and keep rows with date <= min(issue_date, target_end_date). If no rows remain, write 0. Let last_date be the maximum remaining date and target_lag_days = target_end_date - last_date. If target_lag_days <= 28, prediction = admissions of the last row. If target_lag_days > 28, let A be the nearest admissions row to target_end_date - 365 days within 7 days, breaking ties by earlier date; if none, use nearest within 35 days. Let C be the admissions at last_date. Let S be the nearest admissions row to last_date - 365 days within 7 days, breaking ties by earlier date. If A is missing, prediction = median of the last min(12, len) rows, or median of all rows. If A is found, set factor = 1.0; if S is found and S > 0, r = C / S, clip r to [0.8, 1.25], and factor = 1 + 0.25 * (r - 1). If S is missing or S <= 0, keep factor = 1.0. prediction = A * factor. Clip to >=0 and write finite JSON. This avoids zero-denominator division and keeps long-lag fallbacks target-specific rather than a single repeated constant.", "rationale": "n005 full seasonal ratio scaling has MAE 704.4987, worse than parent MAE 685.6, indicating full multiplicative seasonal scaling is too aggressive.", "title": "Long-lag seasonal anchor with shrunk spring ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "target_lag_days=203 selects long branch; A=373, C=150, S=110, clipped ratio 1.25 gives factor 1.0625 and prediction 396.3125."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 685.6. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal naive for long-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation,
  forecast the mean of the last 3 weeks' admissions (captures recent level/trend).
- If the gap exceeds 28 days (long lag):
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row in history to anchor within 7 days.
  3. If found, prediction = that row's admissions value (seasonal naive).
  4. Fallback if not found: median of the last min(12, len(df)) rows.
  5. Fallback if fewer than 3 rows: median of all.
  6. Clip to nonnegative.

Rationale: The parent's ratio scaling (prior_year_target * last_obs / prior_year_same)
amplifies noise because flu seasons are largely independent; a strong or weak
spring does not reliably predict the next fall's intensity. Using the prior-year
target value directly (seasonal naive) provides a stable anchor at the same
calendar period without introducing a noisy multiplicative factor, reducing MAE
on the long-lag origins.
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
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: mean of last 3 admissions
            n = min(3, len(df))
            prediction = df["admissions"].iloc[-n:].mean()
        else:
            # Long lag branch: seasonal naive
            anchor_target = target_end_date - timedelta(days=365)
            prior_year_target = find_nearest_value(df, anchor_target, max_days=7)

            if prior_year_target is not None:
                prediction = float(prior_year_target)
            else:
                # Fallback: median of last min(12, len(df)) rows
                n = min(12, len(df))
                if n >= 3:
                    prediction = df["admissions"].iloc[-n:].median()
                else:
                    prediction = df["admissions"].median()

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
