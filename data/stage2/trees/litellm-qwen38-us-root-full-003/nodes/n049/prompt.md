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

sample_id: n049. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d001", "hypothesis": "For long-lag origins, the last observation can be 5-7 months before target and is from the prior season's tail; it is a poor one-week-ahead level for the next season. A point forecast anchored to the prior-year target-phase value, with persistence removed for lag >=150, should reduce bias on the seven long-lag origins.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv as in the parent and compute lag_days from the last observed date to target_end_date. Compute annual as in the parent: closest row to target_end_date-364d; if fewer than 53 rows use the most recent prior-year ISO-week match; fallback to persistence if annual is nonfinite. If lag_days >=150, override the parent long-lag blend and set forecast=annual. For all other lags, keep the parent's selected-branch logic unchanged. If history is empty, prediction=0. If the lag>=150 fallback persistence is used, still ensure finite and nonnegative. Write ./working/prediction.json. No denominator computations are introduced.", "rationale": "Fixed long_lag has target_lag_days=203, last released row 2024-04-27=2337 after a spring decline, while the target-phase prior-year row is 2023-11-18=3422; parent still blends persistence at 20% when lag >178.", "title": "Long-lag prior-year target-phase analogue", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Enters lag>=150 override: 2023-11-18=3422 is selected as prior-year analogue and 2024-04-27=2337 receives zero persistence weight, so prediction is 3422 within 1e-6 and finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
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
