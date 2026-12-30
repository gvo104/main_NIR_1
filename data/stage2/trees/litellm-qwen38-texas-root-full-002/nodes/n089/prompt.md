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

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "For long-lag origins, the parent scales last year's target by sqrt(this_spring/last_spring), assuming the YoY change in the target season equals the square root of the YoY change in spring. An alternative mechanism directly estimates the seasonal multiplier (target_season_level / spring_level) from historical years and applies it to the current spring level. This is more robust when the spring-to-target ratio is stable across years but the absolute spring level varies. Expected benefit: improved accuracy on the 7 long-lag origins where the spring level is a reliable indicator of season intensity.", "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 14: use the parent's method unchanged (target_anchor * ratio, ratio clipped to [0.1,5.0]). If target_lag_days > 14 (long-lag): (1) Define spring_ref = last_date (the latest observation, which is in the spring/early-summer period for these origins). (2) Find all rows in history where date is within +/-21 days of (target_end_date - 365). Call the nearest one target_anchor. (3) Find all rows in history where date is within +/-21 days of (last_date - 365). Call the nearest one spring_anchor_prior. (4) If both target_anchor and spring_anchor_prior are found and spring_anchor_prior > 0: seasonal_multiplier = target_anchor / spring_anchor_prior. Clip to [0.5, 10.0]. prediction = latest_admission * seasonal_multiplier. (5) If only one or neither is found: fallback to parent's method (target_anchor * sqrt(ratio) with ratio=1.0 if recent_anchor is missing or zero). (6) If multiple historical spring-to-target pairs exist (scan for other years' spring and target dates in history), compute the median multiplier and use that instead of the single-pair ratio. Write prediction to ./working/prediction.json.", "rationale": "In the long_lag case, the parent computes 373*sqrt(150/110)=373*1.169=436. The direct multiplier approach computes 150*(373/110)=150*3.39=509. The two methods differ because the parent assumes Nov_2024/Nov_2023 = sqrt(Apr_2024/Apr_2023), while the alternative assumes Nov_2024/Apr_2024 = Nov_2023/Apr_2023. The latter is a direct seasonal-shape assumption that may be more stable for influenza.", "title": "Direct seasonal multiplier from spring-to-target ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "prediction equals 150 * (373/110) ≈ 509, which is greater than the parent's ≈436 because the direct multiplier (3.39) exceeds sqrt(150/110)=1.17 applied to 373"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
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
