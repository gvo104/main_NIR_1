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

sample_id: n041. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d001", "hypothesis": "A weighted average of up to 5 weeks centered on target_end_date minus 364 days (weights 1,2,3,2,1) captures the local seasonal shape more robustly than a single-week lookup. This reduces anchor noise when the target week's prior-year value is atypical relative to neighboring weeks, improving MAE on fresh origins.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute target_last_year = target_end_date - 364 days. 3. Find all history rows within 28 days of target_last_year. 4. If no rows within 28 days: anchor_val = None (fall back to latest_val as in parent). 5. If rows exist: sort by date, select up to 5 rows centered on target_last_year (closest to target_last_year gets highest weight). Assign weights [1,2,3,2,1] to the 5 rows (or proportionally if fewer). anchor_val = weighted average of their admissions. 6. Compute lag_days = (target_end_date - latest_date).days. 7. If lag_days > 28 (stale): prediction = anchor_val (or latest_val if None). 8. If lag_days <= 28 (fresh): compute ratio as in parent (latest_val / its prior-year counterpart, clipped [0.25,4.0]). If denominator <= 0 or missing: prediction = anchor_val (or latest_val). Otherwise: prediction = anchor_val * ratio. 9. Clamp to finite nonnegative. Fallback: if fewer than 2 rows within 28 days of target_last_year, use the single closest row (parent behavior).", "rationale": "In the short_lag case, the parent's anchor is the single value at 2023-11-25 = 178. The neighboring week 2023-11-18 = 123 (from long_lag calendar rows, same history) and 2023-11-11 = 88 (from short_lag calendar rows) show a rising trend into the anchor week. A center-weighted average of available neighbors (e.g., 88, 123, 178, and possibly 2023-12-02) gives a different anchor than 178 alone, better representing the local seasonal level.", "title": "Center-weighted local seasonal anchor", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "The weighted anchor uses 2023-11-25=178 (center) and 2023-11-11=88 (neighbor within 28 days) with center-weighting, producing an anchor value different from the parent's single-week anchor of 178. The final prediction = weighted_anchor * ratio, which differs from the parent's 178 * 0.625 = 111.25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.0398536576485. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
YoY ratio-adjusted seasonal anchor for weekly NY influenza hospital admissions.

Mechanism:
1. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0.
2. Find the closest history row to target_end_date - 364 days (same week last year).
   If within 28 days, use it as anchor_val; otherwise anchor_val = None.
3. If lag_days > 28 (stale data): prediction = anchor_val (or latest_val if no anchor).
4. If lag_days <= 28 (fresh data):
   a. Find the closest row to latest_date - 364 days (the latest week's prior-year counterpart).
   b. If its admissions (denom) > 0: ratio = latest_val / denom, clipped to [0.25, 4.0].
      prediction = (anchor_val or latest_val) * ratio.
   c. If denom <= 0 or missing: prediction = latest_val.
5. Clamp to finite nonnegative.

Rationale: The pure same-week-last-year lookup (parent, MAE 532.71) discards the
current season's level. When data is fresh, the ratio of the latest observed week
to its own same-week-last-year equivalent estimates how much stronger or weaker
the current year is. Scaling the target anchor by that ratio should reduce error
when year-to-year intensity changes. For stale origins (lag > 28 days), the ratio
is unreliable, so we retain the unadjusted anchor.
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
            # Fresh: try ratio adjustment
            # Find closest row to latest_date - 364 days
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
