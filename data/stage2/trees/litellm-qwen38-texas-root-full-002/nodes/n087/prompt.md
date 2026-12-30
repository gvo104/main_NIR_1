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

sample_id: n087. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d001", "hypothesis": "A linear trend fit to the last 4 weeks, extrapolated one week forward, provides a better level estimate than the single latest observation for short-lag origins. During the rising phase it captures acceleration; during the declining phase it captures deceleration. This improves the ratio numerator and should reduce MAE below 360.43.", "implementation_instructions": "For short-lag (target_lag_days <= 14): take the last min(4, available) weekly admissions values. Fit an OLS linear regression with x = [0, 1, ..., n-1]. Extrapolate to x = n (one week beyond the last observation) to get projected_level. Clip projected_level to [0, inf). Use projected_level as the numerator in the ratio (projected_level / recent_anchor) instead of latest_admission. For long-lag (>14 days): use latest_admission as before (identical to n020). Fallback: if fewer than 3 data points are available for the trend fit, fall back to latest_admission. All other logic (anchor finding, ratio clipping to [0.1, 5.0], zero-denominator handling) unchanged. Required inputs: history.csv, task.json. Uses numpy.polyfit or manual OLS (no new dependencies).", "rationale": "The short_lag recent rows show clear acceleration (46, 63, 95, 182 over the last 4 weeks), indicating the latest value alone underestimates the target week during the rising phase. A linear extrapolation would project a higher level, improving the ratio.", "title": "Trend-extrapolated seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-09"], "expected": "prediction strictly greater than 227.6 (the pure seasonal ratio) because the upward linear trend over the last 4 weeks extrapolates a projected level above the latest observation of 182"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 446.6767857581306. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Single-point seasonal ratio blended with persistence for short-lag origins.

Mechanism:
- Compute target_ref = target_end_date - 365 days. Find the single row in
  history with date closest to target_ref (within ±14 days, expanding to
  ±28 if needed). Call this target_anchor.
- Compute recent_ref = last_date - 365 days. Find the single row in history
  with date closest to recent_ref (within ±14 days, expanding to ±28 if
  needed). Call this recent_anchor.
- ratio = latest_admission / recent_anchor, clipped to [0.1, 5.0].
  If recent_anchor == 0, ratio = 1.0.
- seasonal_ratio_pred = max(0, target_anchor * ratio).
- If target_lag_days <= 14: prediction = 0.5 * seasonal_ratio_pred + 0.5 * latest_admission.
- If target_lag_days > 14: prediction = seasonal_ratio_pred.
- Fallback: if target_anchor or recent_anchor is None, set seasonal_ratio_pred = latest_admission.

Applicability:
- For short-lag origins (≤14 days), the last observed value is a strong
  predictor of next week's admissions. Blending with the seasonal ratio
  at 50/50 reduces variance while retaining the seasonal adjustment.
- For longer-lag origins, the seasonal ratio alone is used as in the parent.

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
    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=max_days))
    ]
    if not window.empty:
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=2 * max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=2 * max_days))
    ]
    if not window.empty:
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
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
        target_lag_days = (target_end_date - last_date).days

        # Find target_anchor
        target_ref = target_end_date - pd.Timedelta(days=365)
        target_anchor = find_nearest_anchor(df, target_ref, max_days=14)

        # Find recent_anchor
        recent_ref = last_date - pd.Timedelta(days=365)
        recent_anchor = find_nearest_anchor(df, recent_ref, max_days=14)

        # Fallback: if either anchor is None, use latest_admission
        if target_anchor is None or recent_anchor is None:
            seasonal_ratio_pred = latest_admission
        else:
            # Compute ratio
            if recent_anchor > 0:
                ratio = latest_admission / recent_anchor
                ratio = float(np.clip(ratio, 0.1, 5.0))
            else:
                ratio = 1.0

            # Compute seasonal ratio prediction
            seasonal_ratio_pred = max(0.0, target_anchor * ratio)

        # Blend based on lag
        if target_lag_days <= 14:
            prediction = 0.5 * seasonal_ratio_pred + 0.5 * latest_admission
        else:
            prediction = seasonal_ratio_pred

    # Ensure nonnegative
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
