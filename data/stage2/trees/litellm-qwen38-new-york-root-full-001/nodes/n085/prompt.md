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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "During season onset, individual weekly admission counts are small and volatile (e.g., 0, 5, 7), making the single-week ratio noisy. Using the median of the last 3-4 valid weekly YoY ratios reduces variance in the intensity estimate, leading to more stable predictions on the 28 fresh origins that dominate the MAE.", "implementation_instructions": "1. Read task.json and history.csv as in parent.\n2. Compute lag_days = (target_end_date - latest_date).days.\n3. If lag_days > 28 (stale): use parent logic unchanged (anchor only).\n4. If lag_days <= 28 (fresh):\n   a. Compute target_last_year = target_end_date - 364 days.\n   b. Compute anchor_val using parent's compute_weighted_anchor (window 28d).\n   c. If anchor_val is None: base = latest_val, else base = anchor_val.\n   d. For each of the last 4 rows in df (from latest going back), compute:\n      - week_date = row's date\n      - yoy_date = week_date - 364 days\n      - Find closest history row to yoy_date within 28 days; if found and its admissions > 0, ratio_i = row_admissions / yoy_admissions.\n      - If not found or yoy_admissions <= 0, skip this week.\n   e. Collect all valid ratios (up to 4). If fewer than 2 valid ratios: fall back to parent's single-week ratio (latest_val / its YoY counterpart, clipped [0.25, 4.0]).\n   f. If 2+ valid ratios: median_ratio = median of the collected ratios; clip to [0.25, 4.0].\n   g. prediction = base * median_ratio.\n5. Clamp to finite nonnegative. Write prediction.json.\nFallback: zero denominators cause that week to be skipped; if all 4 weeks are skipped, fall back to parent's single-week ratio logic; if that also fails (denom=0), use base (anchor or latest_val).", "rationale": "In the short_lag case, the last 6 weeks are 7, 0, 5, 7, 15, 55. The single-week ratio is 55/88=0.625, but if the latest week had been 7 instead of 55, the ratio would be 7/88=0.08 (clipped to 0.25), a 2.5x difference from the true ratio. A median over 3-4 weeks smooths this out.", "title": "Median multi-week YoY ratio for fresh origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction equals anchor * median_ratio where median_ratio is the median of up to 4 weekly YoY ratios from the last 4 weeks (including 55/88=0.625 for 2024-11-09 vs 2023-11-11); anchor is the weighted average of rows within 28 days of 2023-11-25 (includes 178 from that date and 88 from 2023-11-11)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 307.7724460642357. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Center-weighted local seasonal anchor for weekly NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute target_last_year = target_end_date - 364 days.
3. Find all history rows within 28 days of target_last_year.
4. If no rows within 28 days: anchor_val = None (fall back to latest_val).
5. If exactly 1 row: anchor_val = that row's admissions (parent behavior).
6. If 2+ rows: select up to 5 closest to target_last_year, assign proximity-based
   weights (closest=3, next=2, farthest=1), compute weighted average as anchor_val.
7. Compute lag_days = (target_end_date - latest_date).days.
8. If lag_days > 28 (stale): prediction = anchor_val (or latest_val if None).
9. If lag_days <= 28 (fresh): compute ratio = latest_val / its prior-year counterpart
   (clipped [0.25, 4.0]). If denom <= 0 or missing: prediction = anchor_val (or latest_val).
   Otherwise: prediction = anchor_val * ratio.
10. Clamp to finite nonnegative.

Deviation from parent: Replaces the single-week YoY anchor with a center-weighted
average of up to 5 nearby weeks, reducing sensitivity to atypical single-week values
and better capturing the local seasonal shape around the target week's prior-year
counterpart.
"""

import json
import os
import math

import pandas as pd


def compute_weighted_anchor(df, target_last_year, window_days=28):
    """Compute weighted average of up to 5 rows closest to target_last_year within window.

    Returns None if no rows exist within the window.
    Returns the single value if only one row exists (parent behavior).
    """
    mask = (df["date"] - target_last_year).abs() <= pd.Timedelta(days=window_days)
    candidates = df[mask].copy()

    if len(candidates) == 0:
        return None

    if len(candidates) == 1:
        return float(candidates["admissions"].iloc[0])

    # Sort by absolute distance to target_last_year (closest first)
    candidates["dist"] = (candidates["date"] - target_last_year).abs()
    candidates = candidates.sort_values("dist").reset_index(drop=True)

    # Take up to 5 closest
    candidates = candidates.head(5)
    n_sel = len(candidates)

    # Assign weights: closest gets highest weight
    if n_sel == 5:
        weights = [3, 2, 2, 1, 1]
    elif n_sel == 4:
        weights = [3, 2, 2, 1]
    elif n_sel == 3:
        weights = [3, 2, 1]
    else:  # n_sel == 2
        weights = [2, 1]

    total_weight = sum(weights)
    anchor_val = (
        sum(w * v for w, v in zip(weights, candidates["admissions"].values))
        / total_weight
    )
    return float(anchor_val)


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

        # Compute center-weighted anchor
        target_last_year = target_end_date - pd.Timedelta(days=364)
        anchor_val = compute_weighted_anchor(df, target_last_year, window_days=28)

        if lag_days > 28:
            # Stale: use unadjusted anchor
            if anchor_val is not None:
                prediction = anchor_val
            else:
                prediction = latest_val
        else:
            # Fresh: try ratio adjustment
            latest_last_year = latest_date - pd.Timedelta(days=364)
            diffs2 = (df["date"] - latest_last_year).abs()
            idx_denom = diffs2.idxmin()
            min_diff2_days = diffs2.iloc[idx_denom].days

            if min_diff2_days <= 28:
                denom = float(df["admissions"].iloc[idx_denom])
            else:
                denom = 0.0

            if denom > 0:
                ratio = latest_val / denom
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            else:
                # No valid denominator: fall back to anchor or latest
                prediction = anchor_val if anchor_val is not None else latest_val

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
