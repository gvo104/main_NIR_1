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

sample_id: n067. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d001", "hypothesis": "A single observation at the same week last year can be an outlier (e.g., a spike week). Averaging all observations within +/-14 days of target_end_date - 364 gives a more stable estimate of the typical autumn level, reducing MAE on the 7 long-lag origins.", "implementation_instructions": "1. Read history.csv and task.json as before. 2. In the long-lag branch (gap > 21 days): compute target_ly = target_end_date - 364 days. 3. Find all observations in df whose date is within +/-14 days of target_ly. If at least one exists, prediction = mean of their admissions values. 4. If none within 14 days, expand to +/-21 days and take mean of those. 5. If still none, try target_ly - 364 days (two years prior) with same +/-14 then +/-21 logic. 6. If still none, fall back to last finite value. 7. Short-lag branch unchanged from parent. 8. Fallbacks: no finite rows -> 0; fewer than 3 rows -> mean; non-finite -> 0; clip to >= 0.", "rationale": "The long_lag case has target_ly = 2023-11-18 with value 360. The calendar_rows also show 2023-04-29=26 (spring). With 83 rows spanning 2022-10 to 2024-04, observations at 2023-11-11 and 2023-11-25 should exist in history, providing neighbors to average with 360 for a smoother seasonal anchor.", "title": "Smoothed seasonal window for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Forecast is the mean of all observations within +/-14 days of 2023-11-18 (includes 2023-11-18=360 and likely 2023-11-11, 2023-11-25); result should be a smoothed value near 360, not a single point estimate"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 471.82599557572183. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-adjusted seasonal naive for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- When the gap between the last observation and target_end_date is <= 21 days
  (short-lag branch), we compute a ratio of the last observation to its
  364-day-prior counterpart (V / V_ly), then multiply this ratio by the
  prior-year target-week value (T_ly_val). This adapts to the current season's
  intensity while preserving seasonal timing.
- When the gap exceeds 21 days (long-lag branch), we use the parent's logic:
  nearest observation to target_end_date - 364 days; if none within 21 days,
  try target_end_date - 728 days; else last finite value.

Fallbacks:
- No finite rows -> 0
- Fewer than 3 finite rows -> mean of finite rows
- In short-lag: if V_ly not found or V_ly <= 0 or T_ly_val not found -> persistence (V)
- Non-finite result -> 0
- Clip to >= 0

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def find_nearest_value(df, target_date, tolerance_days=21):
    """Find the value in df whose date is closest to target_date within tolerance.
    Returns the value as float, or None if not found within tolerance."""
    diffs = (df["date"] - target_date).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days
    if min_diff_days <= tolerance_days:
        val = df["admissions"].iloc[min_diff_idx]
        if np.isfinite(val):
            return float(val)
    return None


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[df["admissions"].notna()].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap <= 21:
        # Short-lag branch: ratio-adjusted seasonal naive
        V = float(df["admissions"].iloc[-1])
        D = last_date

        # Find V_ly: observation closest to D - 364 days (within 21 days)
        target_vly = D - pd.Timedelta(days=364)
        V_ly = find_nearest_value(df, target_vly, tolerance_days=21)

        # Find T_ly_val: observation closest to target_end_date - 364 days (within 21 days)
        target_tly = target_end_date - pd.Timedelta(days=364)
        T_ly_val = find_nearest_value(df, target_tly, tolerance_days=21)

        if V_ly is not None and V_ly > 0 and T_ly_val is not None:
            pred = T_ly_val * (V / V_ly)
        else:
            # Persistence fallback
            pred = V
    else:
        # Long-lag branch: parent's logic
        target_ly = target_end_date - pd.Timedelta(days=364)

        diffs = (df["date"] - target_ly).abs()
        min_diff_idx = diffs.idxmin()
        min_diff_days = diffs.loc[min_diff_idx].days

        if min_diff_days <= 21:
            candidate = float(df["admissions"].iloc[min_diff_idx])
            if np.isfinite(candidate):
                pred = candidate
            else:
                pred = float(df["admissions"].iloc[-1])
        else:
            # Try target_ly - 364 days (two years before target)
            target_ly2 = target_ly - pd.Timedelta(days=364)
            diffs2 = (df["date"] - target_ly2).abs()
            mask = diffs2 <= pd.Timedelta(days=21)
            if mask.any():
                pred = float(df.loc[mask, "admissions"].mean())
            else:
                pred = float(df["admissions"].iloc[-1])

    # --- Final checks: ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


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
