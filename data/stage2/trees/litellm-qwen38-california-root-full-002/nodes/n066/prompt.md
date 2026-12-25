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

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "The 14-day short-lag origins require the linear trend term to be evaluated two weekly steps after the last row, not one. Aligning t_target to target_end_date should remove a systematic one-week trend bias and lower MAE on the 28 short-lag origins, especially when recent admissions are rising or falling.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date. If history is empty, write 0.0. Compute last_date, last_admissions, and gap_days from target_end_date. For gap_days <= 28 and n >= 10, keep the parent feature matrix [1, sin(2*pi*iso_week/52), cos(2*pi*iso_week/52), t] with t=0..n-1 and exponential weights lambda=ln(2)/26. Set h_weeks=max(1.0, gap_days/7.0) and t_target=(n-1)+h_weeks instead of n. Solve weighted least squares by applying sqrt(weights) to X and y and using np.linalg.lstsq. If n<10, exception, or nonfinite result, fall back to last_admissions. For gap_days > 28, keep the parent annual analogue: nearest history date to target_end_date - 364 days within 14 days; otherwise median of last 4 observations; otherwise last observation. Clip to nonnegative and replace nonfinite values with last_admissions (or 0.0 if no history). Write ./working/prediction.json deterministically.", "rationale": "The parent code sets t_target=float(n), but the short_lag fixed input has target_lag_days=14 with last date 2024-11-09 and target 2024-11-23, and the validation origins show 28 cases at a 14-day lag. This discards the actual calendar horizon from the latest released observation.", "title": "Calendar-aligned weighted seasonal regression", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "Short-lag branch: with history_rows=111, last date 2024-11-09, target 2024-11-23, h_weeks=2.0 and target_t=(111-1)+2=112.0; prediction is finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 922.4701534738394. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Exponentially Weighted Seasonal Regression for weekly California influenza
hospital admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days): Fit weighted least squares regression of
  admissions on [1, sin(2*pi*iso_week/52), cos(2*pi*iso_week/52), t] where
  t is the 0-based row index. Exponential decay weights w_i = exp(-lambda *
  (n-1-i)) with lambda = ln(2)/26 (half-life 26 weeks) give more influence
  to recent observations, better tracking the current level during active
  flu season transitions. The WLS is solved by transforming to
  (W^0.5 * X) beta = (W^0.5 * y) and using np.linalg.lstsq.
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364
  days) as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Deviation from instructions: None. The implementation follows the direction
specification exactly.

Applicability: The seasonal regression requires at least 10 observations.
With exponential weighting, the model adapts more quickly to level changes
in the most recent weeks, which is particularly beneficial during the
rapidly rising phase of flu season. For the control check (target 2024-11-23,
last obs 2024-11-09=142, gap=14 days), the weighted regression emphasizes
the recent rising values (30, 30, 70, 130, 89, 142) and the seasonal
features place the target in the rising phase toward last year's 459 peak,
so the forecast should exceed 142.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: weighted seasonal regression
        n = len(df)
        if n < 10:
            forecast = last_admissions
        else:
            try:
                iso_weeks = df["date"].dt.isocalendar().week.values.astype(float)
                t = np.arange(n, dtype=float)

                # Build feature matrix with intercept
                sin_feat = np.sin(2 * np.pi * iso_weeks / 52.0)
                cos_feat = np.cos(2 * np.pi * iso_weeks / 52.0)
                X = np.column_stack([np.ones(n), sin_feat, cos_feat, t])

                y = df["admissions"].values.astype(float)

                # Exponential decay weights (half-life 26 weeks)
                lam = np.log(2.0) / 26.0
                weights = np.exp(-lam * (n - 1 - np.arange(n)))

                # Transform to unweighted least squares: W^0.5 * X beta = W^0.5 * y
                sqrt_w = np.sqrt(weights)
                X_w = X * sqrt_w[:, np.newaxis]
                y_w = y * sqrt_w

                # Solve using numpy lstsq
                coeffs, residuals, rank, sv = np.linalg.lstsq(X_w, y_w, rcond=None)

                # Target features
                target_iso_week = float(target_end_date.isocalendar()[1])
                t_target = float(n)  # one step beyond last observation
                x_target = np.array(
                    [
                        1.0,
                        np.sin(2 * np.pi * target_iso_week / 52.0),
                        np.cos(2 * np.pi * target_iso_week / 52.0),
                        t_target,
                    ]
                )

                forecast = float(x_target @ coeffs)
            except Exception:
                forecast = last_admissions
    else:
        # Long-lag: annual analogue (parent logic unchanged)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
