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

sample_id: n084. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d000", "hypothesis": "When the target is far from the last observation (stale, lag>28d), the relative peak intensity of the most recent completed flu season versus the prior season signals the upcoming season's strength. Scaling the seasonal anchor by this peak ratio should reduce error on the 7 stale origins where the parent uses the unadjusted anchor.", "implementation_instructions": "1. Read task.json and history.csv as in parent.\n2. Compute lag_days = (target_end_date - latest_date).days.\n3. If lag_days <= 28: use parent logic unchanged (ratio-adjusted anchor).\n4. If lag_days > 28 (stale):\n   a. Compute target_last_year = target_end_date - 364 days.\n   b. Compute anchor_val using the parent's compute_weighted_anchor (window 28d, up to 5 rows, weights [3,2,2,1,1]).\n   c. If anchor_val is None: fall back to latest_val (parent behavior).\n   d. Find recent_peak = max(admissions) in df; get its date recent_peak_date.\n   e. Find prior_peak = max(admissions) among rows where date <= recent_peak_date - 150 days. If no such rows exist (history too short), set prior_peak = None.\n   f. If prior_peak is not None and prior_peak > 0: peak_ratio = recent_peak / prior_peak; peak_ratio = max(0.25, min(4.0, peak_ratio)); prediction = anchor_val * peak_ratio.\n   g. Else (prior_peak missing or zero): prediction = anchor_val (parent fallback).\n5. Clamp to finite nonnegative. Write prediction.json.\nFallback: zero denominator on prior_peak triggers parent behavior (anchor only). History shorter than 150 days before the peak triggers same fallback.", "rationale": "The long_lag case shows the last 6 weeks declining from a peak of 411 (2024-04-06) to 163 (2024-04-27), while the anchor (2023-11-18) is 123. The parent discards the current season's peak information entirely for stale origins. If the 2023-2024 season peaked higher than 2022-2023, the November 2024 target is likely above the 2023-11-18 anchor.", "title": "Peak-ratio scaled anchor for stale origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-06", "2024-04-13", "2024-04-27"], "expected": "prediction equals anchor * clip(411 / prior_peak, 0.25, 4.0) where prior_peak is the max admissions among rows dated on or before 2023-11-07 (150 days before 2024-04-06); anchor is the weighted average of rows within 28 days of 2023-11-18 (includes 123 from that date)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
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
