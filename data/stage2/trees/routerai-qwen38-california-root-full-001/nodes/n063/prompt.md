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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "For long-lag origins (7 of 35, lags 161–203 days), the parent's seasonal naive uses only the prior-year same-week value and ignores whether the current season is running stronger or weaker than last year. A conservative season-to-season ratio (current recent level / prior-year same-period level, clipped to [0.5, 2.0]) applied to the prior-year target can correct systematic inter-season shifts, reducing MAE on the 7 long-lag origins.", "implementation_instructions": "1. Load history.csv and task.json. 2. Compute lag_days. 3. If lag_days > 28 (long-lag branch): a) Find prior_year_target = target_end_date - 364 days; get P = nearest obs within 7 days (seasonal naive value). b) Find prior_year_last = last_date - 364 days; get S = nearest obs within 7 days. c) If P missing: prediction = median of all admissions. d) If S missing or S <= 0: prediction = P (fall back to seasonal naive). e) Otherwise: ratio = last_value / S; ratio_clipped = max(0.5, min(2.0, ratio)); adjusted = P * ratio_clipped; prediction = 0.7 * P + 0.3 * adjusted. 4. Short-lag branch: unchanged from parent. 5. Fallback: empty history → 0. Clamp to >= 0 and finite. Required inputs: history.csv, task.json. The ratio uses only observations already in history.csv (no future data).", "rationale": "In the long_lag fixed input, the last observation is 2024-04-27 (151) and the prior-year same-period observation is 2023-04-29 (26). The raw ratio 151/26 ≈ 5.8 is extreme because the denominator is very small (early-season, low counts). Clipping to 2.0 gives an adjusted prediction of 360*2.0 = 720, which is likely too high; a blend of 0.7*seasonal_naive + 0.3*adjusted (0.7*360 + 0.3*720 = 468) is more conservative. The key observation is that the current spring is substantially above last spring, suggesting the current fall/winter may also be above last year's, so the pure seasonal naive (360) likely under-predicts.", "title": "Long-lag season-to-season ratio with conservative clip", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "P=360 (2023-11-18), S=26 (2023-04-29), last_value=151 (2024-04-27); ratio=151/26≈5.8 clipped to 2.0; adjusted=360*2.0=720; prediction=0.7*360+0.3*720=468.0, which is greater than the parent's seasonal-naive prediction of 360."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 468.77106316344816. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag shrunken seasonal-ratio blend for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  - L = last observed admissions
  - P = admissions closest to (target_end_date - 364 days) within 7 days
  - S = admissions closest to (last_date - 364 days) within 7 days
  - If P missing: prediction = L (persistence fallback)
  - If S missing or S <= 0: prediction = 0.75*L + 0.25*P
  - Else: r = L/S clipped to [0.25, 4.0], r_s = 1 + 0.25*(r-1),
    seasonal = P * r_s, prediction = 0.75*L + 0.25*seasonal
- For long-lag origins (>28 days): seasonal naive (prior year same week),
  fallback to median.
- Fallback: empty history -> 0.

Applicability: The shrunken ratio captures current-season strength relative to
prior year while limiting variance from full ratio scaling. Expected to be
strongest in late-fall weeks where both calendar anchors (P and S) exist.

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Ties choose the earlier date. Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None, False
    mask = date_diffs == min_diff
    candidates = df[mask].sort_values("date")
    return float(candidates["admissions"].iloc[0]), True


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: shrunken seasonal-ratio blend
            L = last_value

            # P: closest to target_end_date - 364 days within 7 days
            prior_target = target_end_date - pd.Timedelta(days=364)
            P, found_P = find_nearest_obs(df, prior_target, max_days=7)

            # S: closest to last_date - 364 days within 7 days
            prior_last = last_date - pd.Timedelta(days=364)
            S, found_S = find_nearest_obs(df, prior_last, max_days=7)

            if not found_P or P is None:
                prediction = L
            elif not found_S or S is None or S <= 0:
                prediction = 0.75 * L + 0.25 * P
            else:
                r = L / S
                r = max(0.25, min(4.0, r))
                r_s = 1.0 + 0.25 * (r - 1.0)
                seasonal = P * r_s
                prediction = 0.75 * L + 0.25 * seasonal
        else:
            # Long-lag: seasonal naive (prior year same week)
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)

            if found and prior_val is not None:
                prediction = prior_val
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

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
