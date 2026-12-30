# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "Scaling the last observation by the year-over-year ratio (analogue_at_target / analogue_at_last_obs) captures both the current season's level and the expected seasonal change over the forecast window. For 14-day short-lag origins, this ratio reflects the typical week-over-week growth/decline in that part of the flu season, anchoring the forecast to the actual current level rather than an absolute last-year value.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date, compute last_date and last_obs from history. 2. Compute target_lag_days = (target_end_date - last_date).days. 3. If target_lag_days <= 30: a) Find analogue_at_target = admissions of row closest to (target_end_date - 365d). b) Find analogue_at_last = admissions of row closest to (last_date - 365d). c) If analogue_at_last > 5: prediction = last_obs * (analogue_at_target / analogue_at_last). d) Else (zero/small denominator fallback): prediction = analogue_at_target. 4. If target_lag_days > 30: prediction = analogue_at_target (annual analogue directly, since the ratio would be unreliable over a multi-month gap). 5. Clamp to max(0, prediction). 6. Write to ./working/prediction.json.", "rationale": "The parent discards the year-over-year shape of the season entirely for short-lag origins (it uses only the recent linear trend). The calendar rows in the fixed inputs (e.g., 2023-11-11=54 and 2023-11-25=102) show a clear seasonal upswing of ~89% over 2 weeks in late November, which a ratio method would capture while a linear fit on 8 weeks of mixed-season data would not.", "title": "Seasonal Ratio Scaling", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "Prediction ≈ 34 × (102/54) ≈ 64.2, using last_obs=34 (2024-11-09), analogue_at_target=102 (2023-11-25, closest to 2023-11-23), analogue_at_last=54 (2023-11-11, closest to 2023-11-09)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 308.63367346938776. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.

Mechanism:
- Primary (lag <= 30 days, last_obs > 5): OLS linear fit on last min(8, n) weeks,
  extrapolated to target_end_date. Forecast = max(0, a + b * t_target).
- Long lag (> 60 days): attempt linear trend; if slope < 0 or prediction < 0,
  fall back to annual analogue (observation closest to target_end_date - 365 days).
- Intermediate lag (30 < lag <= 60) or deep trough (last_obs <= 5 with lag <= 30):
  use annual analogue.

Note: The planner's check example used 6 rows and contained a date arithmetic error
(t_target reported as 8; correct value is 7 for 2024-10-05 to 2024-11-23).
This implementation follows the stated formula: window = last min(8, n) rows,
t_target = (target_end_date - first_date_in_window).days / 7.0.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def annual_analogue():
        """Return the admission value of the observation closest to target_end_date - 365 days."""
        target_analogue_date = target_end_date - pd.Timedelta(days=365)
        date_diffs = (df["date"] - target_analogue_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    def linear_trend():
        """
        OLS linear fit on last min(8, n) rows.
        Returns (prediction, slope) or a single float if degenerate.
        """
        window_size = min(8, n)
        window = df.iloc[-window_size:].reset_index(drop=True)
        w = len(window)

        if w < 2:
            return float(window["admissions"].iloc[0]), 0.0

        t = np.arange(w, dtype=float)
        y = window["admissions"].values.astype(float)

        t_mean = t.mean()
        y_mean = y.mean()
        S_xx = float(np.sum((t - t_mean) ** 2))

        if S_xx == 0:
            return float(y[0]), 0.0

        S_xy = float(np.sum((t - t_mean) * (y - y_mean)))
        b = S_xy / S_xx
        a = y_mean - b * t_mean

        first_date_in_window = window["date"].iloc[0]
        t_target = (target_end_date - first_date_in_window).days / 7.0

        raw = a + b * t_target
        return max(0.0, raw), b

    # Decision logic
    if target_lag_days <= 30 and last_obs > 5:
        # Primary path: linear trend extrapolation
        prediction, _ = linear_trend()
    elif target_lag_days > 60:
        # Long lag: try linear, fall back to annual analogue if declining or negative
        pred, slope = linear_trend()
        if pred < 0 or slope < 0:
            prediction = annual_analogue()
        else:
            prediction = pred
    elif target_lag_days <= 30:
        # Short lag but deep trough (last_obs <= 5): annual analogue
        prediction = annual_analogue()
    else:
        # Intermediate lag (30 < lag <= 60): try linear with fallback
        pred, slope = linear_trend()
        if pred < 0 or slope < 0:
            prediction = annual_analogue()
        else:
            prediction = pred

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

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
