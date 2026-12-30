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

sample_id: n079. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d001", "hypothesis": "Using the mean of all observations within ±7 days of each anchor date (instead of a single point) reduces the variance of the ratio estimate caused by a single anomalous week (e.g., holiday reporting suppression or a one-week spike). This yields more stable predictions across the 35 origins without changing the core multiplicative mechanism.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_anchor_date = target_end_date - 365 days (try 365, 364, 366 offsets) and recent_anchor_date = last_date - 365 days (same offset logic). For each anchor date, collect all rows in df where |date - anchor_date| <= 7 days. If the window has >= 1 observation, set anchor_value = mean of admissions in the window. If the window is empty (should not occur since find_nearest already confirmed a row within 7 days), fall back to the single nearest observation as in the parent. Then compute ratio = target_anchor_value / recent_anchor_value with the same zero-division fallbacks. prediction = latest_admission * ratio. Clip to 0. No new inputs required.", "rationale": "The parent uses single-point anchors; a one-week reporting anomaly at the anchor date would directly distort the ratio. In the short_lag fixed input, the target anchor is 2023-11-25 (534) and the recent anchor is 2023-11-11 (427). If either week had an atypical value, the ratio 534/427 ≈ 1.25 would be biased. Averaging over a ±7-day window (up to 3 weekly observations) provides a more robust local level estimate while preserving the multiplicative seasonal structure.", "title": "Window-smoothed anchor values", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "target_anchor window centered on 2023-11-23 includes 2023-11-25 (534); if it is the sole observation within ±7 days, smoothed target_anchor = 534 and prediction = 182 × 534/427 ≈ 227.6, matching the parent"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 352.9120130747028. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multiplicative seasonal analogue for weekly Texas influenza hospital admissions.

Mechanism:
- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day tolerance,
  trying offsets 365, 364, 366 in order.
- Compute recent_anchor: nearest observation to (last_date - 365 days) within 7-day tolerance,
  trying offsets 365, 364, 366 in order.
- Multiplicative seasonal prediction: latest_admission * (target_anchor_value / recent_anchor_value).
  This captures the prior-year week-over-week change as a multiplicative ratio, which better
  reflects seasonal acceleration in flu upswings where the level changes proportionally
  (e.g., a 25% jump last year should scale the current level by 25%, not add a fixed amount).
- Fallbacks:
  * If recent_anchor_value == 0 (division undefined): use target_anchor_value if > 0, else latest.
  * If latest == 0 but both anchors valid with target > 0: use target_anchor_value.
  * If only target_anchor exists: use target_anchor_value when latest == 0, else latest.
  * If neither anchor exists: use latest if present, else median of all admissions.
- Clip final prediction to 0.

Control check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, latest=182, lag_days=14
  target_anchor: 2024-11-23 - 365d = 2023-11-23 -> nearest is 2023-11-25 (534)
  recent_anchor: 2024-11-09 - 365d = 2023-11-09 -> nearest is 2023-11-11 (427)
  prediction = 182 * 534 / 427 = 97188 / 427 ≈ 227.61 (matches expected ~227.6)
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def find_anchor(df, base_date):
    """Try offsets 365, 364, 366 and return the first nearest row within 7 days."""
    for offset in (365, 364, 366):
        anchor_date = base_date - pd.Timedelta(days=offset)
        row = find_nearest_row(df, anchor_date, tolerance_days=7)
        if row is not None:
            return row
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    # Safety: only use observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Find target_anchor: nearest row to target_end_date - ~365 days
        target_anchor = find_anchor(df, target_end_date)
        # Find recent_anchor: nearest row to last_date - ~365 days
        recent_anchor = find_anchor(df, last_date)

        if target_anchor is not None and recent_anchor is not None:
            target_anchor_value = float(target_anchor["admissions"])
            recent_anchor_value = float(recent_anchor["admissions"])

            if recent_anchor_value > 0:
                if latest_admission > 0 and target_anchor_value > 0:
                    # Main multiplicative branch
                    prediction = (
                        latest_admission * target_anchor_value / recent_anchor_value
                    )
                elif target_anchor_value > 0:
                    # latest == 0 but prior-year target week had activity
                    prediction = target_anchor_value
                else:
                    # target_anchor_value == 0
                    prediction = latest_admission
            else:
                # recent_anchor_value == 0, cannot form ratio
                if target_anchor_value > 0:
                    prediction = target_anchor_value
                else:
                    prediction = latest_admission
        elif target_anchor is not None:
            target_anchor_value = float(target_anchor["admissions"])
            if latest_admission == 0 and target_anchor_value > 0:
                prediction = target_anchor_value
            else:
                prediction = latest_admission
        elif recent_anchor is not None:
            prediction = latest_admission
        else:
            prediction = float(df["admissions"].median())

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
