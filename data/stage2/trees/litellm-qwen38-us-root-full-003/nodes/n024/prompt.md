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

sample_id: n024. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d000", "hypothesis": "During strong seasonal trends (rising or falling), the last observed value systematically under- or over-estimates the next week. A linear trend fitted to the last 4-6 observations, blended with persistence, should reduce MAE on the 28 short-lag (14-day) origins by capturing momentum the parent discards.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute lag_days as before. 3. If lag_days <= 100 (short/mid-lag branch): (a) Take the last n=min(6, len(df)) rows. (b) Fit a linear regression of admissions on row index (0..n-1). (c) Compute trend_forecast = fitted value at index n (one step ahead). (d) Compute R^2 of the fit. (e) If R^2 >= 0.5 and n >= 3: forecast = 0.5 * trend_forecast + 0.5 * persistence. Otherwise: forecast = persistence (fallback to parent). (f) Then apply the same annual-analogue blend as the parent: if lag_days <= 28, w_p=1.0; elif lag_days <= 178, w_p = 1.0 - (lag_days-28)/150*0.8; else w_p=0.2. Final = w_p * (step e result) + (1-w_p) * annual. 4. If lag_days > 100: retain the parent's long-lag cross-season scale factor logic unchanged. 5. Fallbacks: if fewer than 3 rows, use persistence. If trend_forecast is negative, clip to 0. Ensure output is finite and nonnegative.", "rationale": "The short_lag case recent rows show a clear accelerating upward trend: 287, 261, 548, 1070, 1440, 2516 over six weeks. The parent uses pure persistence (w_p=1.0 at lag<=28), yielding a forecast of exactly 2516. A linear trend on these points has a positive slope of roughly 450/week, suggesting the true next-week value is likely above 2516 if the season continues rising.", "title": "Short-lag linear trend blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The last three values (1440, 2516, and the point before at 1070) show a strong positive slope; the linear trend forecast at one step ahead exceeds persistence (2516), so the blended short-lag forecast is strictly greater than 2516."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6187.420823353776. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Cross-season scale factor for long-lag forecast of weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 100), retains the parent's lag-adaptive
    persistence-analogue blend.
  - For long-lag origins (lag_days > 100), computes an annual analogue and
    applies a cross-season scale factor derived from comparing the current
    season's observed peak to the prior year's same-period peak.

  Long-lag branch:
    1. Annual analogue: observation closest to (target_end_date - 364 days).
    2. Current peak: max admissions in the most recent 26 weeks (rows) of history.
    3. Prior peak: max admissions in the 26-week (182-day) window centered on
       (current_peak_date - 364 days).
    4. scale = current_peak / prior_peak, clipped to [0.5, 2.0].
    5. scaled_analogue = analogue * scale.
    6. forecast = 0.2 * persistence + 0.8 * scaled_analogue.

  Fallbacks:
    - If prior_peak is 0 or the prior window has no observations, scale = 1.0
      (reduces to parent's behaviour).
    - If history has 0 rows, output 0.0.
    - Ensure output is finite and nonnegative.

  Deviation from plan: The plan specifies "most recent 26 weeks of history" for
  current peak. Since the data is weekly, we use the last 26 rows (or all rows
  if fewer than 26), which is equivalent to 26 weeks of observations.
"""

import json
import os
import math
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
        # Parent's short-lag / mid-lag logic
        if lag_days <= 28:
            w_p = 1.0
        elif lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2
        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * persistence + (1.0 - w_p) * annual
    else:
        # Long-lag branch: cross-season scale factor

        # Current peak: max in most recent 26 weeks (rows) of history
        n_recent = min(26, len(df))
        recent_df = df.iloc[-n_recent:]
        current_peak = float(recent_df["admissions"].max())
        current_peak_idx = recent_df["admissions"].idxmax()
        current_peak_date = df.loc[current_peak_idx, "date"]

        # Prior year's peak: 26-week window centered on (current_peak_date - 364 days)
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
