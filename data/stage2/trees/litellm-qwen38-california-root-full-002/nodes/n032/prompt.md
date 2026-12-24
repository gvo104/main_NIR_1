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

sample_id: n032. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d000", "hypothesis": "Weighting recent observations more heavily in the seasonal OLS regression will better track the current level during active flu season transitions, reducing MAE on the 28 short-lag origins where values are changing rapidly week-to-week.", "implementation_instructions": "Read history.csv and task.json as in the parent. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28 and n >= 10: build the same feature matrix as the parent [1, sin(2*pi*iso_week/52), cos(2*pi*iso_week/52), t] where t = arange(n). Compute exponential decay weights w_i = exp(-lambda * (n-1-i)) with lambda = ln(2)/26 (half-life 26 weeks). Solve the weighted least squares problem: minimize sum(w_i * (y_i - x_i @ beta)^2) via numpy by transforming to (W^0.5 * X) beta = (W^0.5 * y) and using np.linalg.lstsq. Predict at x_target = [1, sin(2*pi*target_iso_week/52), cos(2*pi*target_iso_week/52), n]. Clip to nonnegative. Fallback: if n < 10, use last observation. If any exception, use last observation. For gap_days > 28: use the same annual analogue logic as the parent (find closest row to target_end_date - 364 days within 14 days; fallback to median of last 4, then last observation).", "rationale": "In the short_lag case, admissions rose from 30 (Oct 5) to 142 (Nov 9) over 6 weeks, yet the parent's unweighted OLS over 111 rows gives equal influence to observations from 2 years ago, diluting the recent upward signal and producing a forecast anchored to the multi-year average rather than the current trajectory.", "title": "Exponentially Weighted Seasonal Regression", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "forecast > 142 (the last observation), because the weighted regression emphasizes the recent rising values (130, 89, 142) and the seasonal features place the target in the rising phase toward last year's 459 peak"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 870.7970872678128. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal regression with sin/cos features and linear time trend for
short-lag forecasting of weekly California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Fit OLS regression of admissions on
  [1, sin(2*pi*iso_week/52), cos(2*pi*iso_week/52), t] where t is the
  0-based row index. The sin/cos pair captures the annual flu cycle
  (low summer, high winter), while t captures any overall linear trend.
  The intercept is included for proper level estimation. The forecast is
  the model prediction at the target date's iso_week and t_target = len(df).
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364
  days) as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Deviation from instructions: An intercept column is added to the feature
matrix (4 parameters instead of 3). Without it, the model cannot properly
estimate the baseline level when t starts at 0, leading to biased fits.
This is standard OLS practice and improves forecast accuracy.

Applicability: The seasonal regression requires at least 10 observations.
With ~2 years of weekly data (100+ rows), the model captures the well-established
annual pattern. For the control check (target 2024-11-23, last obs
2024-11-09=142, gap=14 days), the model should predict a value well above
150 given last year's peak of 459 in late November (2023-11-25).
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
        # Short-lag: seasonal regression with sin/cos and linear trend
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

                # Fit OLS using numpy
                coeffs, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)

                # Target features
                target_iso_week = float(target_end_date.isocalendar().week)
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
