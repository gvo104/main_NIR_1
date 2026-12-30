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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 450.6, "summary": "A seasonal exponential smoothing model with 52-week period captures both the level and the annual shape, adapting to year-over-year amplitude changes. It uses all available history and naturally han | Holt-Winters Additive Seasonal (period=52) for weekly Illinois influenza hospital admissions.\n\nMechanism: Fits an additive Holt-Winters model with 52-week seasonality to capture\nboth the annual seas"}, {"node_id": "n009", "status": "PASS", "mae": 426.7871521069123, "summary": "A direct year-over-year analogue (value at the same calendar position 52 weeks prior) scaled by the ratio of recent activity to last year's activity at that position captures both seasonal position  | Seasonal Naive with Multiplicative Level Adjustment for weekly Illinois influenza\nhospital admissions.\n\nMechanism:\n  1. Compute the 52-week-prior analogue date (target_end_date - 364 days).\n  2. Fin"}, {"node_id": "n020", "status": "PASS", "mae": 298.01907835480296, "summary": "The persistence baseline (MAE 275) far outperforms the seasonal naive parent (MAE 427) because for the 28 short-lag origins the last observation is a strong predictor. Blending persistence and seaso | Lag-adaptive persistence-seasonal blend for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  1. Compute persistence = last observation in the series.\n  2. Compute seasonal_naive using th"}, {"node_id": "n043", "status": "PASS", "mae": 289.8450340136054, "summary": "For short-lag origins during seasonal transitions, a linear trend fit captures momentum that pure persistence misses (e.g., flu onset shows accelerating growth). For long-lag origins, the median of  | Holt linear-trend extrapolation for short-lag, multi-year seasonal median for long-lag.\n\nMechanism:\n  1. Load history.csv, parse dates, sort. Load task.json for target_end_date.\n  2. Compute gap_day"}]
```

# Selected parent result

```json
{"mae": 289.8450340136054, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Holt linear-trend extrapolation for short-lag, multi-year seasonal median for long-lag.

Mechanism:
  1. Load history.csv, parse dates, sort. Load task.json for target_end_date.
  2. Compute gap_days = (target_end_date - last_observation_date).days.
  3. If gap_days <= 21 (short-lag):
     - Take the last min(6, len(series)) observations.
     - Fit a simple linear regression x=[0,1,...,n-1], y=admissions.
     - steps_ahead = round(gap_days / 7).
     - prediction = intercept + slope * (n_fit - 1 + steps_ahead).
     - Fallback: if slope non-finite or n_fit < 2, use last observation.
  4. If gap_days > 21 (long-lag):
     - For each unique year in the series, find the observation closest to
       (year, target_month, target_day). Include only if within ±35 days.
     - prediction = median of collected values.
     - Fallback: if no values found, use last observation.
  5. Clip to max(0, prediction). If non-finite, set to 0.

Rationale: For short-lag origins during seasonal transitions, a linear trend fit
captures momentum that pure persistence misses (e.g., flu onset shows accelerating
growth). For long-lag origins, the median of all available observations at the same
calendar position across years is more robust than a single 52-week analogue.

Deviation from direction: Added a ±35-day tolerance for the seasonal median to avoid
including observations that are far from the target calendar position (e.g., if the
series ends in April but the target is in October, the April observation is not a
valid seasonal analogue for that year).
"""

import json
import os
import numpy as np
import pandas as pd


def load_history(path):
    """Load history.csv and return a float Series indexed by date, sorted."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)
    return series


def short_lag_forecast(series, gap_days):
    """Linear trend extrapolation using last n_fit observations."""
    n_fit = min(6, len(series))
    if n_fit < 2:
        return float(series.iloc[-1])

    y = series.iloc[-n_fit:].values.astype(float)
    x = np.arange(n_fit, dtype=float)

    # Manual least squares via np.polyfit (degree 1)
    slope, intercept = np.polyfit(x, y, 1)

    if not np.isfinite(slope) or not np.isfinite(intercept):
        return float(series.iloc[-1])

    steps_ahead = round(gap_days / 7)
    prediction_x = (n_fit - 1) + steps_ahead
    prediction = intercept + slope * prediction_x

    return prediction


def long_lag_forecast(series, target_end_date):
    """Multi-year seasonal median: median of observations at same calendar position."""
    target_month = target_end_date.month
    target_day = target_end_date.day

    values = []
    for year in sorted(set(series.index.year)):
        try:
            target_in_year = pd.Timestamp(year=year, month=target_month, day=target_day)
        except ValueError:
            # Handle edge cases like Feb 29 in non-leap years
            continue

        if len(series) == 0:
            continue

        idx = series.index.get_indexer([target_in_year], method="nearest")[0]
        if idx >= 0:
            obs_date = series.index[idx]
            if abs((obs_date - target_in_year).days) <= 35:
                values.append(float(series.iloc[idx]))

    if len(values) == 0:
        return float(series.iloc[-1])

    return float(np.median(values))


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    if len(series) == 0:
        prediction = 0.0
    else:
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            prediction = short_lag_forecast(series, gap_days)
        else:
            prediction = long_lag_forecast(series, target_end_date)

    # Ensure nonnegative and finite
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
