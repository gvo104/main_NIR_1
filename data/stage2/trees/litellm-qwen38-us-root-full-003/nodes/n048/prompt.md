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

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "For the 28 origins with 14-day lags, recent weekly influenza momentum is the dominant one-to-two-week signal. When the last three weeks are monotone and the linear trend moves at least 10% away from the last value, the parent's 50/50 seasonal-ratio blend dilutes the momentum; making the trend primary and retaining the seasonal blend only for flat or unstable trends should lower MAE relative to the parent.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date; if empty write 0. Compute target_end_date, last_date, lag_days. For lag_days <= 28: persistence=last value. Trend: use last min(4,n) rows; if n<3 trend=persistence, else OLS on day offsets from first window date, extrapolate to target, clip negative to 0; if slope<0 and extrap<window mean use window mean; if nonfinite trend=persistence. Seasonal: annual=closest row to target-364 (ISO-week fallback if <53 rows; else persistence). For last 3 rows, match closest prior-year row with gap 357-371 days and prior value>0; average ratios; if fewer than 2 valid ratios ratio=1; seasonal=ratio*annual, if nonfinite seasonal=persistence. Monotone=last three admissions are nondecreasing or nonincreasing. Strong=abs(trend-persistence) >= 0.10*max(persistence,1) and sign(trend-persistence)==sign(slope). If monotone and strong, forecast=trend; otherwise forecast=0.5*trend+0.5*seasonal. For lag_days >28 retain the parent long-lag persistence-analogue blend unchanged. Final forecast=max(0,forecast), replace nonfinite with persistence. Write ./working/prediction.json.", "rationale": "Ancestor n010, which used trend extrapolation for short-lag origins, had MAE 6139.39, 455.68 better than selected parent n023 MAE 6595.07; the parent's short-lag change was a 50/50 blend with seasonal ratio.", "title": "Trend-dominant short-lag with seasonal fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Enters short-lag trend-dominant branch: 2024-10-26=1070, 2024-11-02=1440, 2024-11-09=2516 are monotonically increasing, so trend weight is 1 and forecast is the linear trend extrapolation, finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6595.067040449779. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio scaling for short-lag origins in weekly US influenza hospital admissions forecasting.

Mechanism:
  - For short-lag origins (lag_days <= 28):
    1. Compute annual_analogue: the observation closest to (target_end_date - 364 days).
    2. Compute seasonal_ratio: for each of the last 3 observations, find the prior-year
       observation closest to (obs_date - 364 days). Compute ratio_i = admissions_i /
       prior_year_admissions_i. Average valid ratios (where prior_year > 0 and the
       date gap is within [357, 371] days to confirm it is truly a prior-year match).
    3. seasonal_forecast = seasonal_ratio * annual_analogue.
    4. Compute trend_forecast: linear extrapolation on last 4 points.
    5. Blend: forecast = 0.5 * seasonal_forecast + 0.5 * trend_forecast.

  - For long-lag origins (lag_days > 28):
    Retain parent's interpolated persistence-analogue blend.

  The seasonal ratio captures how the current season compares to last year at the same
  calendar position, providing a data-driven scaling factor that adjusts the annual
  analogue for seasonal intensity differences. This is fundamentally different from
  trend extrapolation: it anchors to the known seasonal shape rather than projecting
  the current trajectory.

Fallbacks:
  - If fewer than 2 valid ratio pairs, seasonal_ratio = 1.0 (neutral).
  - If annual_analogue cannot be computed, seasonal_forecast = persistence.
  - If history has 0 rows, prediction is 0.0.
  - Ensure output is finite and nonnegative.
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

    # Compute annual analogue
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        annual = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            candidates = candidates.sort_values("date", ascending=False)
            annual = float(candidates.iloc[0]["admissions"])
        else:
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            annual = float(df.loc[closest_idx, "admissions"])

    if not math.isfinite(annual):
        annual = persistence

    # Branch based on lag
    if lag_days <= 28:
        # Short-lag branch: seasonal ratio + trend blend

        # --- Seasonal ratio computation ---
        n_ratio = min(3, len(df))
        last_n = df.iloc[-n_ratio:]

        valid_ratios = []
        for _, row in last_n.iterrows():
            obs_date = row["date"]
            obs_adm = float(row["admissions"])
            prior_year_target = obs_date - pd.Timedelta(days=364)

            # Find closest observation to prior_year_target
            date_diffs = (df["date"] - prior_year_target).abs()
            closest_idx = date_diffs.idxmin()
            prior_year_adm = float(df.loc[closest_idx, "admissions"])
            prior_year_date = df.loc[closest_idx, "date"]

            # Verify the closest observation is truly a prior-year match
            # (within 364 ± 7 days)
            gap = (obs_date - prior_year_date).days
            if 357 <= gap <= 371 and prior_year_adm > 0:
                valid_ratios.append(obs_adm / prior_year_adm)

        if len(valid_ratios) >= 2:
            seasonal_ratio = float(np.mean(valid_ratios))
        else:
            seasonal_ratio = 1.0

        seasonal_forecast = seasonal_ratio * annual

        # --- Trend extrapolation ---
        n_window = min(4, len(df))
        window = df.iloc[-n_window:].reset_index(drop=True)

        if n_window < 3:
            trend_forecast = float(window["admissions"].mean())
        else:
            first_date = window["date"].iloc[0]
            x = (window["date"] - first_date).dt.days.values.astype(float)
            y = window["admissions"].values.astype(float)

            slope, intercept = np.polyfit(x, y, 1)
            target_x = float((target_end_date - first_date).days)

            trend_extrap = slope * target_x + intercept

            if trend_extrap < 0:
                trend_extrap = 0.0

            window_mean = float(y.mean())
            if slope < 0 and trend_extrap < window_mean:
                trend_extrap = window_mean

            trend_forecast = trend_extrap

        # Blend seasonal and trend components
        forecast = 0.5 * seasonal_forecast + 0.5 * trend_forecast
    else:
        # Long-lag branch: parent's interpolated persistence-analogue blend
        if lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2

        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * persistence + (1.0 - w_p) * annual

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
