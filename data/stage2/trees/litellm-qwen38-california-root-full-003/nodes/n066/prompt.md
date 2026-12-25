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

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "A single V/V_ly ratio is sensitive to one anomalous week. Using the median of up to 4 recent ratios (each observation vs its 364-day-prior counterpart) reduces variance in the intensity estimate while preserving the seasonal timing signal. Expected effect: lower MAE on the 28 short-lag origins where the current single-ratio approach can be skewed by a spike or dip in one week.", "implementation_instructions": "1. Read history.csv and task.json as before. 2. In the short-lag branch (gap <= 21 days): iterate over the last 4 observations (from most recent backward). For each observation at date D_i with value V_i, find the observation closest to D_i - 364 days within 21-day tolerance (call it V_ly_i). If found and V_ly_i > 0, compute ratio_i = V_i / V_ly_i. 3. Collect all valid ratios. If at least 2 valid ratios exist, use their median as the intensity factor. If exactly 1 valid ratio, use it. If 0 valid ratios, fall back to persistence (last value). 4. Find T_ly_val: observation closest to target_end_date - 364 days within 21 days. If found, prediction = T_ly_val * median_ratio. If not found, fall back to persistence. 5. Long-lag branch unchanged from parent. 6. Fallbacks: no finite rows -> 0; fewer than 3 rows -> mean; non-finite result -> 0; clip to >= 0.", "rationale": "The short_lag case shows 2024-11-09=142 and 2023-11-11=231 giving ratio 0.615, but 2024-11-02=89 and 2024-10-26=130 suggest the week-to-week level is volatile. A median of 3-4 ratios would be more robust than the single last-week ratio currently used.", "title": "Median multi-ratio seasonal naive for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "Forecast equals T_ly_val (nearest to 2023-11-25, value 459) multiplied by the median of valid ratios among {142/231, 89/ratio_for_2023-11-04, 130/ratio_for_2023-10-28, 70/ratio_for_2023-10-21}; result should be in range 200-400"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
