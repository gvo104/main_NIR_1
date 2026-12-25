# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d000", "hypothesis": "Adding a fraction (alpha=0.3) of the most recent week-over-week change to the persistence forecast captures seasonal momentum (rising or falling phase) that pure persistence misses. Expected to reduce MAE on the 28 short-lag origins by tracking the direction of the seasonal curve without over-extrapolating.", "implementation_instructions": "Read history.csv and task.json as in the parent. Filter to observations <= issue_date and < target_end_date. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28: if len(df) >= 2, compute prev_val = df['admissions'].iloc[-2]; forecast = last_val + 0.3 * (last_val - prev_val). If len(df) < 2, fall back to forecast = last_val. If gap_days > 28, retain the parent's logic (50/50 blend for 29-91, pure seasonal for >91). Fallback: if the result is negative or non-finite, clip to 0. Required inputs: last two admissions values from the filtered history. The alpha=0.3 is conservative to avoid over-extrapolation at seasonal peaks where the trend reverses.", "rationale": "The short_lag case shows a clear accelerating upward trend in the last 6 weeks (287, 261, 548, 1070, 1440, 2516). Pure persistence predicts 2516, but the week-over-week change of +1076 indicates the season is still rising sharply. A momentum term of 0.3*1076 ≈ 323 would push the forecast to ~2839, better tracking the trajectory. In declining phases the same mechanism would correctly predict lower values.", "title": "Momentum-adjusted persistence for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast exceeds 2516 (last_val) because last_val - prev_val = 2516 - 1440 = 1076 > 0, so the momentum term 0.3*1076 = 322.8 is added, giving forecast ≈ 2838.8."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6235.571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-aware persistence with pure seasonal for long-gap origins.

Mechanism:
- If the gap between the last observation and target_end_date is <= 28 days, use pure
  persistence (last observed value).
- If the gap is 29-91 days, blend 50/50 between persistence and the prior-year
  same-week seasonal value.
- If the gap is > 91 days, use the prior-year same-week seasonal value ALONE.
  Rationale: when the gap exceeds 91 days, the last observation is from a completely
  different seasonal phase (e.g., April tail-end vs November rising phase). Including
  it in a blend biases the forecast toward the off-season level. Using only the
  prior-year same-week value removes this irrelevant signal.

The seasonal anchor is target_end_date minus 364 days (one full year in weeks).
The seasonal value is the admissions count from the closest observation within
28 days of that anchor (ties broken by earlier date).

Fallbacks:
- Empty history after filtering -> prediction 0
- Missing issue_date in task.json -> use target_end_date as the release cutoff
- No seasonal match found (gap > 91) -> fall back to pure persistence
- Zero or missing last_val -> use seasonal value when available

This is a modification of the parent (n012) where the gap>91 branch previously
used a 30/70 blend of persistence and seasonal. The change eliminates the downward
bias from stale off-season observations on the 7 long-gap origins.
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
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)
    else:
        # Fallback: missing issue_date -> use target_end_date as release cutoff
        issue_date = target_end_date

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: only observations published by issue_date and before target
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    # Fallback: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Get last observation
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    # Compute seasonal anchor: target_end_date minus 364 days
    seasonal_anchor = target_end_date - pd.Timedelta(days=364)

    # Find closest observation within 28 days of seasonal_anchor
    date_diffs = (df["date"] - seasonal_anchor).abs()
    min_diff = date_diffs.min()

    seasonal_val = None
    if min_diff <= pd.Timedelta(days=28):
        mask = date_diffs <= pd.Timedelta(days=28)
        candidates = df[mask].copy()
        candidates["abs_diff"] = (candidates["date"] - seasonal_anchor).abs()
        # Sort by absolute difference, then by date (earlier first for ties)
        candidates = candidates.sort_values(["abs_diff", "date"])
        seasonal_val = float(candidates["admissions"].iloc[0])

    # Compute gap in days
    gap_days = (target_end_date - last_date).days

    # Main logic based on gap
    if gap_days <= 28:
        forecast = last_val
    elif gap_days <= 91:
        if seasonal_val is not None:
            forecast = 0.5 * last_val + 0.5 * seasonal_val
        else:
            forecast = last_val
    else:
        # KEY CHANGE: use pure seasonal value for long gaps (>91 days)
        # instead of the parent's 0.3*last_val + 0.7*seasonal_val blend
        if seasonal_val is not None:
            forecast = seasonal_val
        else:
            forecast = last_val

    # Fallback: zero or missing last_val -> use seasonal when available
    if (not np.isfinite(last_val) or last_val == 0) and seasonal_val is not None:
        forecast = seasonal_val

    # Replace nonfinite values with last_val
    if not np.isfinite(forecast):
        forecast = last_val if np.isfinite(last_val) else 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
