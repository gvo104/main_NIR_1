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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "For the 7 stale origins (lag 161-203 days), the parent uses the unadjusted same-week-last-year anchor, implicitly assuming identical season intensity. When the current season is markedly stronger or weaker than last year (as in the long_lag case where April admissions are ~4x last year), the anchor under- or over-predicts. A damped ratio from the latest observation to its prior-year counterpart, applied to the anchor, captures the season-level shift while the 0.5 damping prevents over-committing to a single-week ratio from a different part of the season.", "implementation_instructions": "1. Read task.json and history.csv. Sort by date. 2. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0. 3. Find anchor: row closest to target_end_date - 364 days; accept if within 28 days, else anchor_val = None. 4. If lag_days <= 28 (fresh): use single-week ratio (same as Direction 1): find prior-year counterpart of latest obs within 28 days; if prior_val > 0, ratio = latest_val/prior_val clipped to [0.25, 4.0], else ratio = 1.0; prediction = (anchor_val or latest_val) * ratio. 5. If lag_days > 28 (stale): find prior-year counterpart of latest obs (row closest to latest_date - 364 days, within 28 days). If anchor_val is not None and prior_val > 0: raw_ratio = latest_val / prior_val; damped_ratio = 1 + (raw_ratio - 1) * 0.5; clip damped_ratio to [0.25, 4.0]; prediction = anchor_val * damped_ratio. Else: prediction = anchor_val if available, else latest_val. 6. Clamp to finite nonnegative. Fallback: if n == 0, prediction = 0. If no prior counterpart for stale origin, fall back to unadjusted anchor.", "rationale": "In the long_lag fixed input, the latest observation (2024-04-27, 163) is 4.4x its prior-year counterpart (2023-04-29, 37), indicating a much stronger current season. The unadjusted anchor (2023-11-18, 123) ignores this. A damped ratio of 1 + (4.41-1)*0.5 = 2.70 would adjust the anchor to ~332, reflecting the stronger season without fully trusting the extreme April ratio.", "title": "Damped season-intensity ratio for stale origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "lag_days=203 (stale). raw_ratio = 163/37 ≈ 4.41. damped_ratio = 1+(4.41-1)*0.5 ≈ 2.70. anchor = 123. prediction ≈ 123 * 2.70 ≈ 332."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 415.6438233793292. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-week ratio-adjusted seasonal anchor for weekly NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - latest_date).days.
3. If lag_days > 28 (stale): use parent logic (anchor or latest_val).
4. If lag_days <= 28 (fresh):
   a. Find anchor: closest row to target_end_date - 364 days within 28 days.
   b. Compute multi-week ratio: for each of the last min(4, n) weeks, find its
      closest prior-year counterpart (date - 364 days) within 28 days.
      Collect pairs (current_val, prior_val) where prior_val > 0.
   c. If at least 2 valid pairs: ratio = sum(current_vals) / sum(prior_vals),
      clipped to [0.25, 4.0].
   d. If exactly 1 valid pair: use that pair's ratio (single-week fallback).
      If 0 valid pairs: prediction = latest_val.
   e. prediction = (anchor_val or latest_val) * ratio.
5. Clamp to finite nonnegative.

Rationale: The parent computes ratio from a single week (latest_val / its prior-year
counterpart). A single-week ratio is sensitive to weekly noise. Averaging over the
last 4 weeks (and their prior-year counterparts) smooths the ratio estimate, giving
a more stable intensity adjustment and reducing MAE on fresh origins.
"""

import json
import os
import math

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Treat non-finite admissions as 0
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce").fillna(0)

        latest_date = df["date"].iloc[-1]
        latest_val = float(df["admissions"].iloc[-1])

        # lag_days: how far the latest observation is from target
        lag_days = (target_end_date - latest_date).days
        if lag_days < 0:
            lag_days = 0

        # Find anchor: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx_anchor = diffs.idxmin()
        min_diff_days = diffs.iloc[idx_anchor].days

        if min_diff_days <= 28:
            anchor_val = float(df["admissions"].iloc[idx_anchor])
        else:
            anchor_val = None

        if lag_days > 28:
            # Stale: use unadjusted anchor
            if anchor_val is not None:
                prediction = anchor_val
            else:
                prediction = latest_val
        else:
            # Fresh: multi-week ratio adjustment
            num_weeks = min(4, n)
            current_vals = []
            prior_vals = []

            for i in range(n - num_weeks, n):
                curr_date = df["date"].iloc[i]
                curr_val = float(df["admissions"].iloc[i])

                # Find closest prior-year counterpart
                prior_date_target = curr_date - pd.Timedelta(days=364)
                diffs2 = (df["date"] - prior_date_target).abs()
                idx_prior = diffs2.idxmin()
                min_diff2_days = diffs2.iloc[idx_prior].days

                if min_diff2_days <= 28:
                    prior_val = float(df["admissions"].iloc[idx_prior])
                    if prior_val > 0:
                        current_vals.append(curr_val)
                        prior_vals.append(prior_val)

            if len(current_vals) >= 2:
                # Multi-week ratio
                ratio = sum(current_vals) / sum(prior_vals)
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            elif len(current_vals) == 1:
                # Single-week ratio fallback
                ratio = current_vals[0] / prior_vals[0]
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            else:
                # No valid pairs
                prediction = latest_val

    # Clamp to finite nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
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
