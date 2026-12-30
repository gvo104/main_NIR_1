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

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "The 364-day analogue captures the seasonal level, and the ratio of recent actuals to their own 364-day analogues captures how this season's intensity compares to last year. Scaling the target's analogue by this ratio anchors the forecast to the seasonal level while adjusting for year-over-year variation, outperforming a raw 4-point linear trend that is sensitive to single-week noise and ignores the seasonal baseline.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv sorted by date. 2. Compute gap = (target_end_date - last_obs_date).days. 3. If gap > 28: use the parent's long-gap logic (0.5*analogue + 0.5*last_obs) unchanged. 4. If gap <= 28 (short-gap branch): a) For each of the last 4 observations (date_i, value_i), find the history row closest to (date_i - 364 days) within ±7 days; call its value A_i. b) For each pair where A_i > 0, compute ratio_i = value_i / A_i. c) If at least 2 ratios are available: R = median of ratios. d) Find the 364-day analogue A_target for target_end_date (closest row within ±7 days). e) If A_target found: prediction = R * A_target. f) Fallback: if fewer than 2 ratios or A_target not found, use the parent's damped trend (last 4 obs, OLS slope, 0.5 damping). 5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json. Fallback for empty history: output 0.0.", "rationale": "The parent's damped trend on the short_lag case gives 378 (last_obs 347 + 0.5*62.4 slope), which is barely above the last observation. But the 364-day analogue for the target (2023-11-25) is 701, and the most recent ratio is 347/462≈0.75, suggesting a prediction near 526. The trend approach discards the seasonal level entirely, anchoring to the last observation rather than the seasonal expectation.", "title": "Seasonal-ratio scaling for short-gap origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Short-gap branch taken (gap=14≤28). The 364-day analogue for target 2024-11-23 is 2023-11-25 (value 701). The most recent ratio is 347/462≈0.75 (2024-11-09 vs 2023-11-11). Prediction should equal median_ratio × 701, which is in [400,750], distinctly above the parent's 378 and anchored to the seasonal level."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 342.45285714285717. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped trend extrapolation for short-gap origins with damped 364-day analogue for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch):
   a) Take the last min(4, len(df)) observations.
   b) If count >= 3: fit OLS slope (x=0..n-1, y=values). prediction = last_obs + 0.5 * slope.
   c) If count < 3: prediction = last_obs (persistence fallback).
4. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days.
   b) Find the history row closest to analogue_date within ±7 days; call its value A.
   c) If found: prediction = 0.5 * A + 0.5 * last_obs_value.
   d) Fallback if no row within ±7 days: use persistence (last_obs_value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: output 0.0.

This extends the parent's persistence-based short-gap branch with a damped linear trend
that captures short-term momentum (seasonal ramp-up or decline) while remaining conservative
via the 0.5 damping factor on the slope. The long-gap branch retains the parent's damped
364-day analogue logic.
"""

import json
import math
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # If history is empty, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Short-gap branch: damped linear trend
        n = min(4, len(df))
        recent = df["admissions"].iloc[-n:].values.astype(float)

        if n >= 3:
            x = np.arange(n, dtype=float)
            y = recent
            # OLS slope: slope = cov(x,y) / var(x)
            slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum(
                (x - x.mean()) ** 2
            )
            prediction = last_obs_value + 0.5 * slope
        else:
            # Persistence fallback for very short history
            prediction = last_obs_value
    else:
        # Long-gap branch: damped 364-day analogue (parent logic)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row closest to analogue_date within ±7 days
        date_diff = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diff.idxmin()
        min_diff = date_diff.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=7):
            A = float(df["admissions"].loc[min_diff_idx])
            prediction = 0.5 * A + 0.5 * last_obs_value
        else:
            # Fallback: persistence
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = last_obs_value
    prediction = max(0.0, prediction)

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
