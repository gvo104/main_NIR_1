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

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "Averaging ratios from up to 3 recent observations (paired with their 364-day-prior counterparts) reduces variance in the ratio estimate compared to using only the single latest valid pair. On the 28 short-lag origins, individual weekly values are noisy; a 2-3 week ratio is more stable and expected to reduce MAE by 5-15 points on average.", "implementation_instructions": "In the short-lag branch (gap <= 21):\n1. Compute target_ly = target_end_date - 364 days.\n2. Find seasonal_base as before (nearest obs to target_ly within 21 days, value > 0). If none, fall back to last observation.\n3. Take the last up to 3 finite observations from the history.\n4. For each, compute prior_target = obs_date - 364 days and find the nearest observation within 21 days with value > 0.\n5. Collect all valid (recent_value, prior_value) pairs.\n6. If >= 2 valid pairs: ratio = mean(recent_values) / mean(prior_values).\n7. If exactly 1 valid pair: ratio = that single ratio (same as parent).\n8. If 0 valid pairs: prediction = seasonal_base (same as parent fallback).\n9. prediction = seasonal_base * ratio. Clip to [0, inf), ensure finite.\n\nRequired inputs: history.csv, task.json (same as parent). No new dependencies.\nFallback: if fewer than 3 finite rows, use mean of available rows (same as parent edge case).", "rationale": "The parent uses only the first valid ratio found scanning from newest to oldest. The short_lag fixed input shows recent values 142 (2024-11-09) and 89 (2024-11-02) with a common prior-year counterpart at 2023-11-11 (231), giving individual ratios of 0.615 and 0.385. A single-pair ratio is highly sensitive to one week's noise; the mean (0.5) is more representative of the current-season intensity relative to last year.", "title": "Multi-pair ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "At least 2 valid pairs are found (2024-11-09→2023-11-11, 2024-11-02→2023-11-11), so the multi-pair branch is taken. Ratio = (142+89)/2 / (231+231)/2 = 115.5/231 ≈ 0.5. Seasonal base = 459 (2023-11-25, nearest to 2023-11-23). Prediction ≈ 229.5."}}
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
Long-lag 364-day seasonal base for weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap <= 21 days (short-lag branch): identical to parent — find seasonal base
   at target_end_date - 364, scan last 3 observations for a 364-day ratio, and
   predict seasonal_base * ratio (or seasonal_base if no valid ratio).
3. If gap > 21 days (long-lag branch, the key modification):
   a. Compute target_ly = target_end_date - 364 days.
   b. Find the nearest observation to target_ly in the full history; accept as
      seasonal base only if within 21 days and value > 0.
   c. If a valid seasonal base is found, use it directly as the prediction.
      (No ratio is applied because in the long-lag case the recent observations
      are from a different season, making a ratio based on them misleading.)
   d. Fallback: if no valid seasonal base, use the last finite observation.
4. Clip to [0, inf) and ensure finite.

Rationale: In long-lag origins (gap 161-203 days), the last observation is from
a different season (e.g., April end-of-season for a November target). The parent's
persistence strategy uses a stale value (e.g., 151 from April) when the true target
is in peak season (e.g., 360 from the same week last year). Using the 364-day-prior
observation directly captures the seasonal level and is expected to reduce MAE
on the 7 long-lag origins by an estimated 100-250 each.

Control check trace:
- target_end_date = 2024-11-16, last obs = 2024-04-27 (value 151), gap = 203 > 21.
- target_ly = 2024-11-16 - 364 = 2023-11-18. Nearest obs: 2023-11-18, value 360.
- Within 21 days (0 days), value > 0. Prediction = 360. Matches expected.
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


def find_nearest_obs(df, target_date, max_days=21):
    """Find the nearest observation to target_date. Returns (value, days_diff) or (None, None)."""
    diffs = (df["date"] - target_date).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days
    if min_diff_days <= max_days:
        val = float(df["admissions"].iloc[min_diff_idx])
        if val > 0:
            return val, min_diff_days
    return None, None


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)
    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap > 21:
        # --- Long-lag branch: 364-day seasonal base ---
        target_ly = target_end_date - pd.Timedelta(days=364)
        seasonal_base, _ = find_nearest_obs(df, target_ly, max_days=21)

        if seasonal_base is not None:
            pred = seasonal_base
        else:
            # Fallback: last finite observation
            pred = float(df["admissions"].iloc[-1])

        pred = max(0.0, float(pred))
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Short-lag branch (same as parent) ---
    target_ly = target_end_date - pd.Timedelta(days=364)
    seasonal_base, _ = find_nearest_obs(df, target_ly, max_days=21)

    if seasonal_base is None:
        # No valid base: use last finite value
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Scan last up to 3 finite rows from newest to oldest for a valid ratio ---
    ratio = None
    recent = df.tail(3)

    for i in range(len(recent) - 1, -1, -1):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])

        prior_target = d - pd.Timedelta(days=364)
        prior_val, prior_diff = find_nearest_obs(df, prior_target, max_days=21)

        if prior_val is not None:
            ratio = v / prior_val
            break

    # --- Compute prediction ---
    if ratio is not None:
        pred = seasonal_base * ratio
    else:
        pred = seasonal_base

    # --- Final safety: clip and ensure finite ---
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
