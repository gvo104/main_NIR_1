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

sample_id: n040. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d000", "hypothesis": "Averaging the ratio over the last 4 weeks (and their prior-year counterparts) reduces variance in the ratio estimate. When the latest single week is noisy relative to its prior-year counterpart, the multi-week ratio gives a more stable intensity adjustment, lowering MAE on the 28 fresh origins.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute lag_days = (target_end_date - latest_date).days. 3. If lag_days > 28 (stale): use parent logic (anchor or latest_val). 4. If lag_days <= 28 (fresh): (a) Find anchor: closest row to target_end_date - 364 days within 28 days. (b) Compute multi-week ratio: for each of the last min(4, n) weeks, find its closest prior-year counterpart (date - 364 days) within 28 days. Collect pairs (current_val, prior_val) where prior_val > 0. (c) If at least 2 valid pairs: ratio = sum(current_vals) / sum(prior_vals), clipped to [0.25, 4.0]. (d) If fewer than 2 valid pairs: fall back to single-week ratio (parent behavior). If no valid pair at all: prediction = latest_val. (e) prediction = (anchor_val or latest_val) * ratio. 5. Clamp to finite nonnegative. Fallback: if history has fewer than 4 rows, use min(4, n) weeks. If denominator sum is 0, fall back to latest_val.", "rationale": "The parent computes ratio = latest_val / (latest_val's prior-year counterpart) from a single week. In the short_lag case, the latest week is 55 vs prior-year 88, giving ratio 0.625. A single-week ratio is sensitive to weekly noise; averaging over 4 weeks smooths this. The 4 recent weeks (5, 7, 15, 55) average to 20.5, and their prior-year counterparts (including 2023-11-11=88) give a different average denominator, yielding a more robust ratio.", "title": "Multi-week ratio-adjusted seasonal anchor", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2024-11-02"], "expected": "The multi-week ratio uses the average of last 4 weeks (5,7,15,55) divided by the average of their prior-year counterparts (including 2023-11-11=88). This ratio will differ from the parent's single-week ratio of 55/88=0.625, producing a prediction different from 111.25."}}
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
