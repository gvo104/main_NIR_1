# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n071. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d001", "hypothesis": "Using the median of the 3 nearest prior-year observations to (target_end_date - 364d) reduces sensitivity to a single anomalous week in the prior-year data. This provides a more robust seasonal estimate, particularly benefiting long-lag origins where the seasonal analogue carries 90% weight. Expected effect: lower MAE on origins where the single closest prior-year point is an outlier relative to its neighbors.", "implementation_instructions": "Steps: (1) Read task.json and history.csv as in parent. (2) Compute gap_days. (3) Compute analogue_date = target_end_date - 364d. (4) Find the 3 observations in df with dates closest to analogue_date (by absolute day difference). If fewer than 3 rows exist in df, use all available. Compute seasonal_analogue = median of their admissions values. If 0 rows, seasonal_analogue = None. (5) Branch on gap_days as in parent: if <= 21, forecast = 0.6*last_obs + 0.4*seasonal_analogue (or last_obs if None). If 22-60, forecast = 0.5*mean(last3) + 0.5*seasonal_analogue (or mean(last3) if None). If > 60, forecast = 0.9*seasonal_analogue + 0.1*mean(last3) (or mean(last3) if None). (6) Clip to nonnegative, NaN to 0. Required inputs: history.csv, task.json. Fallback: if history empty, write 0.0; if no observations near analogue_date, use recent_mean as in parent.", "rationale": "The parent's seasonal analogue is a single point (closest to target-364d within 21 days). In the long_lag case, the single point 2023-11-18 (123) carries 90% of the forecast weight. If neighboring weeks differ substantially, the single point may misrepresent the typical seasonal level, inflating MAE on the 7 long-lag origins.", "title": "Median 3-point seasonal analogue", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "Forecast = 0.9 * median(3 nearest obs to 2023-11-17) + 0.1 * (217+163+366)/3. The 3-point median differs from the single-point value 123 (from 2023-11-18), so the forecast differs from the parent's 0.9*123+0.1*248.67=140.3."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 281.7333333333333. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Simple weighted blend for short lags in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- If gap_days <= 21 (short lag):
  - last_obs = last admissions value
  - seasonal_analogue_target = admissions at the row closest to (target_end_date - 364d) within 21 days (ties → earlier)
  - If seasonal_analogue_target is None: forecast = last_obs
  - Else: forecast = 0.6 * last_obs + 0.4 * seasonal_analogue_target
- If 22 <= gap_days <= 60 (medium lag):
  - forecast = 0.5 * mean(last 3) + 0.5 * seasonal_analogue_target (or mean(last 3) if analogue is None)
- If gap_days > 60 (long lag):
  - forecast = 0.9 * seasonal_analogue_target + 0.1 * mean(last 3) (or mean(last 3) if analogue is None)
- Clip to nonnegative, NaN to 0.
- Fallback: if history is empty, write 0.0.

Rationale: The parent's prior-year ratio scaling (target_value/base_value clipped to [0.5, 3.0])
introduces instability when base values are small or when the prior-year pattern diverges from
the current season. A fixed 0.6/0.4 blend tilts toward the current level to capture momentum
in the most common 14-day lag origins while still incorporating seasonal information.
This recovers the performance of n007 (MAE 306.70) which used a 50/50 blend, while tilting
slightly toward the current observation.
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest(df, target_date, max_days=21):
    """Find the row in df closest to target_date within max_days. Ties → earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None
    candidates = df[diffs <= pd.Timedelta(days=max_days)]
    cand_diffs = (candidates["date"] - target_date).abs()
    min_cand_diff = cand_diffs.min()
    tied = candidates[cand_diffs == min_cand_diff]
    earliest_idx = tied["date"].idxmin()
    return float(df.loc[earliest_idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Find seasonal analogue target: closest to (target_end_date - 364d) within 21 days
    analogue_date = target_end_date - pd.Timedelta(days=364)
    seasonal_analogue_target = find_closest(df, analogue_date, max_days=21)

    # Branch based on gap_days
    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])
        if seasonal_analogue_target is None:
            forecast = last_obs
        else:
            forecast = 0.6 * last_obs + 0.4 * seasonal_analogue_target
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    else:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.9 * seasonal_analogue_target + 0.1 * recent_mean
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
