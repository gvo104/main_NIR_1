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

sample_id: n088. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d000", "hypothesis": "The parent's short-lag prediction equals latest * (target_anchor / recent_anchor), which applies the prior year's week-over-week growth rate. When that growth rate is extreme (e.g., the prior year had a sharp spike or dip in that specific week), the prediction is unreliable. Blending with persistence via geometric mean regularizes toward the recent level, reducing MAE on origins where the prior-year WoW rate was an outlier. Expected benefit: modest MAE reduction on a subset of the 28 short-lag origins where the prior-year growth rate deviates from typical.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 14 (short-lag): (1) Find target_anchor as in parent (nearest row to target_end_date-365, within +/-14 days, expand to +/-28). Fallback: median of admissions. (2) Find recent_anchor as in parent (nearest row to last_date-365, within +/-14, expand to +/-28). Fallback: median of first 52 rows or overall median. (3) Compute P_yoy = target_anchor * (latest / recent_anchor), clipped to [0, inf]. If recent_anchor==0, P_yoy = latest. (4) P_persist = latest. (5) prediction = sqrt(max(0, P_yoy) * P_persist). If P_yoy is 0, prediction = 0. If target_lag_days > 14: use the parent's method unchanged (target_anchor * sqrt(ratio), ratio clipped to [0.1,5.0], fallback ratio=1.0). Write prediction to ./working/prediction.json.", "rationale": "In the short_lag case, target_anchor=534 (2023-11-25) and recent_anchor=427 (2023-11-11), giving a WoW growth of 534/427=1.25. The parent predicts 182*1.25=227.5. If the prior year's growth was unusually high or low at that specific week, the prediction overshoots or undershoots. The geometric mean with persistence (182) gives sqrt(227.5*182)=203.5, a more conservative estimate.", "title": "Geometric-mean blend of YoY growth and persistence for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "prediction equals sqrt(P_yoy * 182) where P_yoy = 534*(182/427)≈227.5, giving ≈203.5, which is strictly between 182 and 227.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 350.24572232299334. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Single-point seasonal ratio with geometric shrinkage for long-lag origins,
for weekly Texas influenza hospital admissions forecasting.

Mechanism:
- Compute target_ref = target_end_date - 365 days. Find the single row in
  history with date closest to target_ref (within ±14 days, expanding to
  ±28 if needed). Call this target_anchor.
- Compute recent_ref = last_date - 365 days. Find the single row in history
  with date closest to recent_ref (within ±14 days, expanding to ±28 if
  needed). Call this recent_anchor.
- ratio = latest_admission / recent_anchor, clipped to [0.1, 5.0].
  If recent_anchor == 0, ratio = 1.0.
- If target_lag_days > 14: ratio_shrunk = sqrt(ratio) (geometric mean with 1.0,
  regularizing toward no year-over-year change).
- If target_lag_days <= 14: ratio_shrunk = ratio (unchanged from parent).
- prediction = max(0, target_anchor * ratio_shrunk).

Applicability:
- Works for both short-lag and long-lag forecast origins.
- For long-lag origins (target_lag_days > 14), the cross-seasonal ratio is
  noisier because it compares spring levels to estimate a November
  year-over-year change. Shrinking via geometric mean (ratio^0.5) reduces
  the impact of extreme ratios.

Deviation from plan: None. The implementation follows the planner direction
exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_anchor(df, ref_date, max_days=14):
    """Find the single row in df with date closest to ref_date within max_days.
    If none within max_days, expand to 2*max_days. If still none, return None."""
    # Try ±14 days first
    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=max_days))
    ]
    if not window.empty:
        # Find the row with date closest to ref_date
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Expand to ±28 days
    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=2 * max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=2 * max_days))
    ]
    if not window.empty:
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows <= target_end_date (safety)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Compute target_lag_days
        target_lag_days = (target_end_date - last_date).days

        # Step 3: Find target_anchor
        target_ref = target_end_date - pd.Timedelta(days=365)
        target_anchor = find_nearest_anchor(df, target_ref, max_days=14)
        if target_anchor is None:
            target_anchor = float(df["admissions"].median())

        # Step 4: Find recent_anchor
        recent_ref = last_date - pd.Timedelta(days=365)
        recent_anchor = find_nearest_anchor(df, recent_ref, max_days=14)
        if recent_anchor is None:
            # Fallback: median of first 52 rows
            if len(df) >= 52:
                recent_anchor = float(df["admissions"].iloc[:52].median())
            else:
                recent_anchor = float(df["admissions"].median())

        # Step 5: Compute ratio
        if recent_anchor > 0:
            ratio = latest_admission / recent_anchor
            ratio = float(np.clip(ratio, 0.1, 5.0))
        else:
            ratio = 1.0

        # Step 6: Apply shrinkage for long-lag origins
        if target_lag_days > 14:
            ratio_shrunk = np.sqrt(ratio)
        else:
            ratio_shrunk = ratio

        # Step 7: Compute prediction
        prediction = max(0.0, target_anchor * ratio_shrunk)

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
