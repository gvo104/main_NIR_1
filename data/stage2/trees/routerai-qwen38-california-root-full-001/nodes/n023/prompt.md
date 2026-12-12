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

sample_id: n023. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d001", "hypothesis": "Reverting short-lag to pure persistence (last observation) recovers the n004 advantage (516 vs 609.65). For long-lag, replacing the single nearest prior-year point with the median of up to 3 prior-year observations within 14 days of the candidate date reduces sensitivity to a single anomalous week while preserving the seasonal signal. Expected effect: short-lag MAE improves by ~94 points (back to n004 level); long-lag improves slightly by denoising the seasonal anchor.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28: prediction = last_obs_val (pure persistence). If no observations: prediction = 0. 4. If gap_days > 28: cand = target_end_date - 364 days. Collect all observations within 14 days of cand (inclusive). If count >= 1: prediction = median of those admissions values. If count == 0: expand to 28 days; if still 0: use overall median of all admissions; if history empty: 0. 5. Clip to [0, inf]; if not finite, set to 0. Write to ./working/prediction.json. Fallback for zero denominators: not applicable (no division). Fallback for empty history: prediction = 0.", "rationale": "n004 (persistence + prior-year nearest) achieved MAE 516.03, substantially better than the parent's 609.65. The weighted average introduced systematic under-forecasting during ramp-up. For long-lag, the single nearest prior-year point (e.g., 2023-11-18:360 in the long_lag case) can be noisy; the median of nearby weeks provides a more robust seasonal baseline without changing the core mechanism.", "title": "Pure persistence short-lag with prior-year median-of-3 long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Branch: gap=203>28, cand=2023-11-18, observations within 14 days of cand include 2023-11-18(360); if only one found, median=360; prediction=360 (same as parent's nearest-point result when only one candidate exists in window)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 609.6485714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Weighted recent average for short-lag forecast of weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: use a weighted average of the last up-to-3 observations
  (most recent first): 0.6*v1 + 0.25*v2 + 0.15*v3.
  If only 2 available: 0.7*v1 + 0.3*v2.
  If only 1 available: v1 (persistence fallback).
  If 0: prediction = 0.
- If gap_days > 28: use prior-year same-week analogue (target_end_date - 364 days),
  finding the nearest observation within 7 days (ties broken toward later date).
  Fallback chain: median within 28 days of candidate, overall median, 0.

Applicability: For short-lag origins (gap <= 28 days), a weighted average of the
last 3 observations smooths week-to-week noise while retaining responsiveness to
the current epidemic level. For long-lag origins (gap > 28 days), recent data is
stale and the prior-year same-week value provides a seasonally relevant baseline.

No material deviation from the planner direction.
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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Weighted average of last up-to-3 observations (most recent first)
            n = len(df)
            if n >= 3:
                v1 = float(df.iloc[-1]["admissions"])
                v2 = float(df.iloc[-2]["admissions"])
                v3 = float(df.iloc[-3]["admissions"])
                prediction = 0.6 * v1 + 0.25 * v2 + 0.15 * v3
            elif n == 2:
                v1 = float(df.iloc[-1]["admissions"])
                v2 = float(df.iloc[-2]["admissions"])
                prediction = 0.7 * v1 + 0.3 * v2
            elif n == 1:
                prediction = float(df.iloc[-1]["admissions"])
            else:
                prediction = 0.0
        else:
            # Prior-year analogue
            cand = target_end_date - pd.Timedelta(days=364)

            diff = (df["date"] - cand).abs()
            mask_7 = diff <= pd.Timedelta(days=7)

            if mask_7.any():
                candidates = df[mask_7].copy()
                candidates["dist"] = (candidates["date"] - cand).abs()
                candidates = candidates.sort_values(
                    ["dist", "date"], ascending=[True, False]
                )
                prediction = float(candidates.iloc[0]["admissions"])
            else:
                # Fallback 1: median of rows within 28 days of cand
                mask_28 = (df["date"] - cand).abs() <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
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
