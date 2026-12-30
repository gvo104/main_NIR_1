# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n084. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d000", "hypothesis": "The fixed ±21-day window includes prior-year rows from different phases of the seasonal curve, biasing the weighted anchor away from the nearest date. A ±7-day window centers on the closest observation, reducing bias when the prior-year season changes rapidly. Expected benefit: lower MAE on short-lag origins (28/35) where the prior-year season is in a steep phase and the nearest row is the most representative.", "implementation_instructions": "Modify weighted_anchor calls in main(): change primary tolerance_days from 21 to 7, and fallback tolerance_days from 35 to 14. All other logic remains identical: ratio = latest_admission / recent_anchor, clip ratio to [0.1, 5.0], prediction = target_anchor * ratio, clip to 0. Required inputs: ./input/history.csv (date, admissions), ./input/task.json (target_end_date). Fallback: if no prior-year rows within ±7 days of target_ref_date, expand to ±14; if still none, use median of all admissions as prediction. Same fallback chain for recent_anchor. Deterministic, no new dependencies.", "rationale": "In the short_lag case, 2023-11-11=427 and 2023-11-25=534 show a 25% change over 14 days. The parent's ±21-day window includes both, pulling the weighted anchor toward ~514 instead of the nearer 534. The ancestor n003 (single nearest row, MAE 360.65) outperformed the parent's multi-analogue approach (MAE 373.36), confirming that proximity matters more than averaging in steep seasonal phases.", "title": "Narrow seasonal anchor window to ±7 days", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "target_ref_date=2023-11-23; only 2023-11-25 (diff=2d) falls within ±7 days, so target_anchor≈534 (not the parent's ~514); 2023-11-11 (diff=12d) is excluded; prediction≈534×ratio where ratio=182/recent_anchor"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 373.3625149782645. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Distance-weighted multi-analogue seasonal anchor for weekly Texas influenza hospital admissions.

Mechanism:
- Instead of selecting a single nearest prior-year row as the seasonal anchor, we compute
  a distance-weighted average of ALL prior-year rows within ±21 days of the anchor date.
  Weight for each row = 1.0 / (1.0 + abs(date_diff_days)).
- This reduces sensitivity to date misalignment when the prior-year season changes rapidly
  near the target date (e.g., 2023-11-11=427 vs 2023-11-25=534, a 25% change over 2 weeks).
- The ratio (latest_admission / recent_anchor) scales the target anchor to account for
  year-over-year level shifts.
- If ratio is out of [0.1, 5.0] or recent_anchor is zero/non-finite, use target_anchor directly.
- Fallback: if no prior-year rows found at ±21 days, expand to ±35. If still none,
  use median of all admissions. Clip final prediction to 0.

Check trace (short_lag case):
  target_end_date = 2024-11-23
  target_ref_date = 2024-11-23 - 365 = 2023-11-23
  Rows within ±21 days of 2023-11-23 (window 2023-11-02 to 2023-12-14):
    2023-11-25: diff=2, weight=1/3, admissions=534
    2023-11-11: diff=12, weight=1/13, admissions=427
    (possibly other rows in window)
  target_anchor = (534*(1/3) + 427*(1/13) + ...) / ((1/3) + (1/13) + ...)
  With just these two: (178 + 32.85) / (0.3333 + 0.0769) = 210.85 / 0.4103 ≈ 514

  last_date = 2024-11-09, latest_admission = 182
  recent_ref_date = 2024-11-09 - 365 = 2023-11-09
  Rows within ±21 days of 2023-11-09 (window 2023-10-19 to 2023-11-30):
    2023-11-11: diff=2, weight=1/3
    2023-11-25: diff=16, weight=1/17
    (possibly others)
  recent_anchor = weighted average of those rows

  ratio = 182 / recent_anchor (expected in [0.1, 5.0])
  prediction = target_anchor * ratio
"""

import json
import os
import numpy as np
import pandas as pd


def weighted_anchor(df, ref_date, tolerance_days=21):
    """
    Compute distance-weighted average of admissions for rows within tolerance_days of ref_date.
    Weight = 1.0 / (1.0 + abs(date_diff_days)) for each row.
    Returns None if no rows found in the window.
    """
    mask = (df["date"] >= ref_date - pd.Timedelta(days=tolerance_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=tolerance_days)
    )
    window = df[mask]

    if window.empty:
        return None

    date_diffs = (window["date"] - ref_date).abs().dt.total_seconds() / 86400.0
    weights = 1.0 / (1.0 + date_diffs.values.astype(float))
    values = window["admissions"].values.astype(float)

    total_weight = weights.sum()
    if total_weight == 0:
        return None

    return float(np.average(values, weights=weights))


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Step 2: Compute target_ref_date = target_end_date - 365 days
        target_ref_date = target_end_date - pd.Timedelta(days=365)

        # Step 3: Find target_anchor with distance-weighted average
        target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=21)
        if target_anchor is None:
            target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=35)
        if target_anchor is None:
            # Fallback: median of all admissions
            prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

        # Step 5: Compute recent_anchor
        recent_ref_date = last_date - pd.Timedelta(days=365)
        recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=21)
        if recent_anchor is None:
            recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=35)

        # Steps 6-8: Compute prediction using ratio
        if (
            recent_anchor is not None
            and recent_anchor > 0
            and np.isfinite(recent_anchor)
        ):
            ratio = latest_admission / recent_anchor
            if np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
                prediction = target_anchor * ratio
            else:
                prediction = target_anchor
        else:
            # recent_anchor is zero, None, or non-finite: use target_anchor directly
            prediction = target_anchor

        # Step 9: Clip to nonnegative
        prediction = max(0.0, float(prediction))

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
