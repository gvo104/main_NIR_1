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

sample_id: n023. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d001", "hypothesis": "The ratio of current-week admissions to prior-year admissions at the same calendar position (the 'seasonal strength ratio') captures how the current season compares to last year. Applying this ratio to the prior year's target-week value produces a forecast that automatically scales with seasonal intensity, reducing MAE when the current season is stronger or weaker than last year. This mechanism is fundamentally different from trend extrapolation: it anchors to the known seasonal shape rather than projecting the current trajectory. Expected benefit: more stable forecasts during the mid-season when trend extrapolation is sensitive to single-week noise.", "implementation_instructions": "1. Read history.csv and task.json. 2. Compute lag_days. 3. If lag_days <= 28: (a) Compute annual_analogue as in parent (closest observation to target_end_date - 364 days). (b) Compute seasonal ratio: for each of the last 3 observations, find the prior-year observation closest to (obs_date - 364 days). Compute ratio_i = admissions_i / prior_year_admissions_i. Average the valid ratios (where prior_year_admissions_i > 0) to get seasonal_ratio. (c) seasonal_forecast = seasonal_ratio * annual_analogue. (d) Also compute the parent's trend extrapolation (linear on last 4 points) as trend_forecast. (e) Blend: forecast = 0.5 * seasonal_forecast + 0.5 * trend_forecast. 4. If lag_days > 28: retain parent's long-lag logic. 5. Fallbacks: if fewer than 2 valid ratio pairs are available (prior-year value missing or zero), set seasonal_ratio = 1.0 (neutral, equivalent to using raw annual). If annual_analogue cannot be computed, set seasonal_forecast = persistence. Ensure output is finite and nonnegative.", "rationale": "The short_lag case provides calendar_rows with 2023-11-11=2776 and 2023-11-25=4387. The current value 2516 (2024-11-09) vs. prior-year 2776 (2023-11-11) gives a ratio of ~0.91, indicating a slightly milder season. The parent uses the raw annual value 4387 directly, which may over-predict if the current season is consistently ~9-10% below last year throughout.", "title": "Seasonal ratio scaling for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02"], "expected": "The seasonal ratio for 2024-11-09 is 2516/2776≈0.906 (matching 2023-11-11). The seasonal_forecast = 0.906*4387≈3975. Since the ratio is below 1.0, the seasonal-ratio component is lower than the raw annual (4387), confirming the branch correctly identifies a milder current season and the blended forecast is between the trend (~3590) and seasonal (~3975) values."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6139.392628571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-extrapolated short-lag forecast for weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 28), fit a linear trend to the last
    min(4, len(df)) observations and extrapolate to target_end_date.
    This captures directional momentum during the influenza season.
    The trend extrapolation is blended with the annual analogue (0.7/0.3).
  - For long-lag origins (lag_days > 28), retain the parent's interpolated
    persistence-analogue blend.

  Short-lag branch:
    1. Take last min(4, len(df)) rows.
    2. Fit linear regression (numpy polyfit degree 1) of admissions vs. day-index
       (days from first observation in the selected window).
    3. Extrapolate to the day-index corresponding to target_end_date.
    4. If the extrapolated value is negative, clip to 0.
       If the slope is negative and the extrapolated value is below the mean
       of the selected window, use the mean instead.
    5. Blend: forecast = 0.7 * trend_extrap + 0.3 * annual_analogue.

  Long-lag branch (parent logic):
    forecast = w_p * persistence + (1 - w_p) * annual_analogue
    where w_p interpolates linearly from 1.0 (at lag=28) to 0.2 (at lag=178+).

Fallbacks:
  - If history has 0 rows, prediction is 0.0.
  - If fewer than 3 rows available for trend fitting, use mean of available rows.
  - If annual analogue cannot be computed, set equal to persistence.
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
        # Main mechanism: find observation closest to anchor date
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
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            annual = float(df.loc[closest_idx, "admissions"])

    # If annual is somehow not finite, fall back to persistence
    if not math.isfinite(annual):
        annual = persistence

    # Branch based on lag
    if lag_days <= 28:
        # Short-lag branch: trend extrapolation
        n_window = min(4, len(df))
        window = df.iloc[-n_window:].reset_index(drop=True)

        if n_window < 3:
            # Not enough points for a meaningful trend; use mean
            trend_forecast = float(window["admissions"].mean())
        else:
            # Day indices relative to first observation in window
            first_date = window["date"].iloc[0]
            x = (window["date"] - first_date).dt.days.values.astype(float)
            y = window["admissions"].values.astype(float)

            # Fit linear regression (degree 1)
            slope, intercept = np.polyfit(x, y, 1)

            # Day index for target_end_date
            target_x = float((target_end_date - first_date).days)

            # Extrapolate
            trend_extrap = slope * target_x + intercept

            # Clip negative values
            if trend_extrap < 0:
                trend_extrap = 0.0

            # If slope is negative and extrapolated value is below mean, use mean
            window_mean = float(y.mean())
            if slope < 0 and trend_extrap < window_mean:
                trend_extrap = window_mean

            trend_forecast = trend_extrap

        # Blend with annual analogue
        forecast = 0.7 * trend_forecast + 0.3 * annual
    else:
        # Long-lag branch: parent's interpolated persistence-analogue blend
        if lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2

        # Ensure weight is in [0, 1]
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
