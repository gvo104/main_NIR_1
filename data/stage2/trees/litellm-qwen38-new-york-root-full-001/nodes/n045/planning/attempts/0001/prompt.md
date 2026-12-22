# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 392.84272108843527, "summary": "When recent observations show a consistent directional trend (e.g., season onset), a linear fit to the last 6 weeks extrapolated to the target captures momentum better than a static level. Most usef | Linear trend on last 6 weeks, clamped at zero.\n\nMechanism: Fit OLS (y = a + b*x, x=0..k-1) to the last min(6, n) observations.\nExtrapolate to target_end_date via weeks_ahead = (target_end_date - las"}, {"node_id": "n009", "status": "PASS", "mae": 334.0398536576485, "summary": "The flu season repeats in shape but varies in peak intensity year-over-year. Scaling last year's target-week value by the ratio of this year's latest observation to last year's same-week value captu | Seasonal ratio (year-over-year intensity scaling) for weekly NY flu admissions.\n\nMechanism:\n- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value\n  by the ratio of this yea"}, {"node_id": "n021", "status": "PASS", "mae": 384.3658021036155, "summary": "Single-week observations during early season ramp can be noisy (0, 5, 7, 15, 55 in short_lag). Using the mean of the last 2 weeks for the ratio numerator reduces variance from single-week spikes whi | Two-week average ratio (year-over-year intensity scaling) for weekly NY flu admissions.\n\nMechanism:\n- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value\n  by the ratio of "}, {"node_id": "n045", "status": "PASS", "mae": 324.2755543803684, "summary": "The ratio approach assumes last year's seasonal shape is preserved and only the amplitude changes. Holt-Winters with weekly seasonality (period=52) learns the full seasonal profile, level, and trend | Holt-Winters exponential smoothing for weekly NY flu admissions forecasting.\n\nMechanism:\n- When n >= 104 (at least 2 full seasons): Use statsmodels Holt-Winters\n  (ExponentialSmoothing) with additiv"}]
```

# Selected parent result

```json
{"mae": 324.2755543803684, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Holt-Winters exponential smoothing for weekly NY flu admissions forecasting.

Mechanism:
- When n >= 104 (at least 2 full seasons): Use statsmodels Holt-Winters
  (ExponentialSmoothing) with additive trend and additive seasonality
  (period=52). This learns the full 52-week seasonal profile, level, and
  trend from all available history, capturing interannual shape shifts
  that a single-point ratio cannot.
  Forecast horizon = (target_end_date - last_date).days // 7 weeks.
  prediction = max(0, forecast value at the target horizon).

- When n < 104 (insufficient for 2 full seasons): Fall back to single-week
  seasonal ratio: S_target * (last_value / S_recent), where S_target is
  the observation closest to target_end_date - 364 days and S_recent is
  the observation closest to last_date - 364 days. If S_recent == 0,
  fall back to S_target.

Fallbacks:
- Empty history: prediction = 0.
- If ExponentialSmoothing raises an exception: fall back to single-week ratio.
- Prediction clamped to >= 0.

Applicability: Most useful when the seasonal shape or peak timing shifts
year-over-year, which a single-point ratio cannot capture. The full seasonal
profile learned by Holt-Winters provides a more robust forecast when the
flu season's temporal structure changes between years.
"""

import json
import os

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def seasonal_ratio_fallback(df, target_end_date):
    """Single-week seasonal ratio fallback."""
    n = len(df)
    if n == 0:
        return 0.0

    last_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # S_target: admissions of row closest to target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)
    diffs_target = (df["date"] - target_last_year).abs()
    idx_target = diffs_target.idxmin()
    S_target = float(df["admissions"].iloc[idx_target])

    # S_recent: admissions of row closest to last_date - 364 days
    recent_last_year = last_date - pd.Timedelta(days=364)
    diffs_recent = (df["date"] - recent_last_year).abs()
    idx_recent = diffs_recent.idxmin()
    S_recent = float(df["admissions"].iloc[idx_recent])

    if S_recent > 0:
        prediction = S_target * (last_value / S_recent)
    else:
        prediction = S_target

    return max(0.0, prediction)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n < 104:
        # Insufficient for 2 full seasons: use seasonal ratio fallback
        prediction = seasonal_ratio_fallback(df, target_end_date)
    else:
        # Holt-Winters path
        try:
            series = df["admissions"].astype(float).values

            # Compute forecast steps from last observation to target
            last_date = df["date"].iloc[-1]
            forecast_steps = (target_end_date - last_date).days // 7

            if forecast_steps <= 0:
                # Target is at or before last observation (safety)
                prediction = float(series[-1])
            else:
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                forecast = fitted.forecast(forecast_steps)
                prediction = float(forecast[-1])
        except Exception:
            # Fallback to seasonal ratio
            prediction = seasonal_ratio_fallback(df, target_end_date)

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
