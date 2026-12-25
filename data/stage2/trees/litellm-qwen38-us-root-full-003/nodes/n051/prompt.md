# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "Holt's method (exponential smoothing with trend) uses exponentially decaying weights, giving more influence to recent observations during rapid changes while retaining memory of the broader trajectory. This adapts the effective window to the data's volatility, potentially reducing error across all seasonal phases (rise, peak, fall) compared to a fixed-window linear regression.", "implementation_instructions": "In the short/mid-lag branch (lag_days<=100), replace the linear regression trend with Holt's method: (1) Take last n=min(6,len(df)) rows. (2) Initialize L=y[0], T=y[1]-y[0]. (3) For t=2..n-1: L=α*y[t]+(1-α)*(L+T); T=β*(L_new-L_old)+(1-β)*T. Use α=0.7, β=0.5 (fixed, deterministic). (4) holt_forecast = L + T. (5) Clip holt_forecast to 0 if negative. (6) step_e = 0.5*holt_forecast + 0.5*persistence. Fallback: if n<2, step_e=persistence. The annual-analogue blend and long-lag branch remain unchanged.", "rationale": "The parent's 6-point linear fit assigns equal weight to all points. In the short_lag example, the oldest point (287) is from a very different regime than the newest (2516), dragging the slope down. Holt's with α=0.7,β=0.5 on the same 6 points yields a forecast of ≈2911 (between the 6-point linear 2541 and 3-point linear 3121), representing an adaptive compromise.", "title": "Holt's exponential smoothing for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-11-02", "2024-11-09"], "expected": "Holt's (α=0.7,β=0.5) on all 6 recent rows [287,261,548,1070,1440,2516] yields forecast≈2911; step_e=0.5*2911+0.5*2516≈2714, between the parent's 6-point result (2528) and a 3-point result (2819)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5497.439870972823. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag linear trend blend for weekly US influenza hospital admissions.

Mechanism:
  - For short/mid-lag origins (lag_days <= 100):
    1. Take the last n=min(6, len(df)) rows.
    2. Fit a linear regression of admissions on row index (0..n-1).
    3. Compute trend_forecast = fitted value at index n (one step ahead).
    4. Compute R² of the fit.
    5. If R² >= 0.5 and n >= 3: step_e = 0.5 * trend_forecast + 0.5 * persistence
       Otherwise: step_e = persistence
    6. Apply annual-analogue blend:
       if lag_days <= 28: w_p = 1.0
       elif lag_days <= 178: w_p = 1.0 - (lag_days-28)/150*0.8
       else: w_p = 0.2
       Final = w_p * step_e + (1-w_p) * annual

  - For long-lag origins (lag_days > 100): retain parent's cross-season scale factor.

  Fallbacks:
    - If history has 0 rows, output 0.0.
    - If trend_forecast is negative, clip to 0.
    - If R² is undefined (zero variance), treat as no trend (use persistence).
    - Ensure output is finite and nonnegative.

  Deviation from plan: None. The plan's "row index" is implemented as sequential
  integer positions (0..n-1) over the last n rows, which captures the local
  momentum regardless of any calendar gaps within those rows.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue: observation closest to (target_end_date - 364 days)
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    closest_idx = date_diffs.idxmin()
    annual = float(df.loc[closest_idx, "admissions"])

    if not math.isfinite(annual):
        annual = persistence

    if lag_days <= 100:
        # Short/mid-lag branch with linear trend blend
        n = min(6, len(df))

        if n >= 3:
            # Take last n rows
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n, dtype=float)

            # Fit linear regression: y = slope * x + intercept
            slope, intercept = np.polyfit(x, y, 1)

            # Trend forecast at index n (one step ahead)
            trend_forecast = slope * n + intercept

            # Clip negative trend
            if trend_forecast < 0:
                trend_forecast = 0.0

            # Compute R²
            y_pred = slope * x + intercept
            ss_res = float(np.sum((y - y_pred) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))

            if ss_tot > 0:
                r_squared = 1.0 - ss_res / ss_tot
            else:
                # All values identical; no meaningful trend
                r_squared = 0.0

            if r_squared >= 0.5:
                step_e = 0.5 * trend_forecast + 0.5 * persistence
            else:
                step_e = persistence
        else:
            # Fewer than 3 rows, use persistence
            step_e = persistence

        # Apply annual-analogue blend
        if lag_days <= 28:
            w_p = 1.0
        elif lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2
        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * step_e + (1.0 - w_p) * annual
    else:
        # Long-lag branch: cross-season scale factor (unchanged from parent)
        n_recent = min(26, len(df))
        recent_df = df.iloc[-n_recent:]
        current_peak = float(recent_df["admissions"].max())
        current_peak_idx = recent_df["admissions"].idxmax()
        current_peak_date = df.loc[current_peak_idx, "date"]

        prior_center = current_peak_date - pd.Timedelta(days=364)
        window_start = prior_center - pd.Timedelta(days=91)
        window_end = prior_center + pd.Timedelta(days=91)

        prior_mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        prior_df = df[prior_mask]

        if len(prior_df) > 0:
            prior_peak = float(prior_df["admissions"].max())
            if prior_peak > 0:
                scale = current_peak / prior_peak
                scale = max(0.5, min(2.0, scale))
            else:
                scale = 1.0
        else:
            scale = 1.0

        scaled_analogue = annual * scale
        forecast = 0.2 * persistence + 0.8 * scaled_analogue

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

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
