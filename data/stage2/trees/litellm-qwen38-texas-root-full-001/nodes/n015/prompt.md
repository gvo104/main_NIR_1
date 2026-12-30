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

sample_id: n015. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d001", "hypothesis": "The parent uses a single (analogue, pre_analogue) pair and a single recent observation, making the forecast sensitive to anomalous values in any one week. Computing the seasonal ratio at multiple offsets (1-week, 3-week, 5-week slopes) and averaging them, combined with a recency-weighted average of the last 4 observations, reduces variance from single-week noise while preserving the core mechanism of scaling current intensity by expected seasonal slope.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute d0 = target_end_date - 364 days. 3. Compute multi-point ratios: for k in [1, 3, 5], compute ratio_k = value(d0) / value(d0 - 14*k days) using find_value_at_date with max_diff_days=14. Discard any ratio where the denominator is 0 or missing. Average the remaining ratios. If no valid ratio, fall back to the parent's single ratio. 4. Compute smoothed recent: take the last 4 observations (or fewer if history is short), apply exponential weights [0.4, 0.3, 0.2, 0.1] (normalized to sum to 1, adjusted if fewer than 4 points). 5. Prediction = smoothed_recent * average_ratio. 6. Fallback: if average_ratio is unavailable (all denominators zero or missing), use the direct analogue. If analogue is also missing, use mean of last 3. 7. Clamp to nonnegative finite. Required inputs: history.csv, task.json. No new external data needed.", "rationale": "In the short_lag fixed input, recent values are 63, 95, 182 (last 3 weeks). The parent uses only 182. A weighted average (e.g., weights 0.5, 0.25, 0.15, 0.1 for last 4 weeks) gives a slightly lower but more stable base. The seasonal ratio 534/427 ≈ 1.25 is based on one pair; averaging with ratios at wider offsets (e.g., value at target-392 and target-406) provides a more robust slope estimate.", "title": "Multi-point seasonal ratio with smoothed recent level", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The smoothed recent (weighted avg of 182, 95, 63, and the 4th-most-recent) differs from the parent's single 182, and the multi-point ratio differs from the single 534/427. The prediction should be a finite nonnegative number that differs from the parent's 182*(534/427)≈227.6, reflecting the averaged ratio and smoothed base."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 335.8978118206787. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.

Mechanism: The primary signal combines annual seasonality with current-season intensity.
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Compute d1 = d0 - 14 days (one week before the analogue).
3. Find the 'analogue' value at d0 (exact match or nearest within 14 days).
4. Find the 'pre_analogue' value at d1 (exact match or nearest within 14 days).
5. Let 'recent' = the admissions value of the last row in the filtered history.
6. If pre_analogue > 0 and both are found: prediction = recent * (analogue / pre_analogue).
   This scales the current observation by the seasonal slope from the previous year.
7. Fallback (if pre_analogue is 0/missing or analogue is missing): use parent logic
   (analogue if found, else closest within 14 days of d0, else mean of last 3, else 0).

Applicability: Best when the current season is tracking at a different intensity than
the previous year. The ratio captures the expected seasonal progression (rising/falling)
while anchoring to the current season's actual level.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Nearest within max_diff_days
    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        d1 = pd.Timestamp(target_end_date - timedelta(days=378))

        # Find analogue and pre_analogue
        analogue = find_value_at_date(df, d0, max_diff_days=14)
        pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

        # Get the most recent observation
        recent = float(df.iloc[-1]["admissions"])

        # Primary mechanism: seasonal ratio scaling
        if pre_analogue is not None and pre_analogue > 0 and analogue is not None:
            ratio = analogue / pre_analogue
            prediction = recent * ratio
        else:
            # Fallback: parent logic
            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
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
