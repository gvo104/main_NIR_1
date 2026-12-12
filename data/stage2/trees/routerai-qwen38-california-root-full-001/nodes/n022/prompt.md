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

sample_id: n022. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d000", "hypothesis": "When the prior-year week-over-week ratio is available and the target is in the ramp-up phase (ratio > 1), scaling the last observation by that ratio captures the epidemic trajectory better than persistence or averaging. Expected effect: reduces under-forecasting during rapid ramp-up weeks (Oct–Dec) where the parent's weighted average pulls the forecast below the last observation. For 28 short-lag origins, the ratio should be computable in most cases since history spans 83+ rows covering the prior year.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28: compute the prior-year reference dates. last_obs_py = last_obs_date - 364 days; target_py = target_end_date - 364 days. Find the observation nearest to last_obs_py (within 7 days, tie-break later) → val_py_last. Find the observation nearest to target_py (within 7 days, tie-break later) → val_py_target. If both found and val_py_last > 0: ratio = val_py_target / val_py_last; prediction = last_obs_val * ratio. If ratio > 5 or ratio < 0.2, fall back to persistence (last_obs_val). If either prior-year value not found or val_py_last == 0: fall back to persistence (last_obs_val). 4. If gap_days > 28: use prior-year same-week analogue as in parent (target_end_date - 364 days, nearest within 7 days, fallback to median within 28 days, then overall median). 5. Clip prediction to [0, inf]; if not finite, set to 0. Write to ./working/prediction.json.", "rationale": "The parent's weighted average (0.6/0.25/0.15) scored 609.65 MAE, worse than pure persistence (n004, 516.03). In the short_lag fixed input, the last 6 values are 30,30,70,130,89,142 showing a clear upward ramp; the weighted average gives 127 while the last observation is 142. The prior-year calendar rows (2023-11-11:231, 2023-11-25:459) show a ratio of ~1.99, indicating the epidemic roughly doubled week-over-week at that point last year. Scaling the current level by this seasonal growth factor is a distinct mechanism from both persistence and averaging.", "title": "Seasonal-ratio short-lag with persistence fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Branch: gap=14<=28, prior-year values found (231 and 459), ratio=459/231≈1.99, prediction=142*1.99≈283 (not persistence 142, not weighted avg 127)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
