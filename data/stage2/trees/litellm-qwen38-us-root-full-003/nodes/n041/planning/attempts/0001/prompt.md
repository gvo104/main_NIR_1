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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 12079.371428571429, "summary": "Averaging the same calendar week across all available years smooths out year-to-year magnitude variation and provides a robust seasonal baseline. Most useful when the current season's trajectory is  | Multi-year Seasonal Mean: same calendar week across all available years.\n\nMechanism:\n  For k = 1, 2, 3, ...:\n    anchor_k = target_end_date - 364*k days (preserves Saturday alignment)\n    Find the o"}, {"node_id": "n008", "status": "PASS", "mae": 6730.1537414966, "summary": "For the 28 short-lag origins (target_lag_days=14), a linear trend fitted to the last 6 weekly observations and extrapolated 2 weeks ahead captures the seasonal acceleration/deceleration that the par | Linear trend extrapolation with lag-based switching.\n\nMechanism:\n  1. Compute target_lag_days = (target_end_date - last_obs_date).days.\n  2. Short-lag branch (target_lag_days <= 21):\n     - Take the"}, {"node_id": "n019", "status": "PASS", "mae": 6450.641697756933, "summary": "The ratio of the last observation to its same-calendar-week historical mean captures the year-specific intensity multiplier. Applying this ratio to the target week's seasonal expected value projects | Seasonal ratio scaling for short-lag, with seasonal mean for long-lag.\n\nMechanism:\n  1. Compute target_lag_days = (target_end_date - last_obs_date).days.\n  2. Short-lag branch (target_lag_days <= 21"}, {"node_id": "n041", "status": "PASS", "mae": 6203.506712278893, "summary": "The ratio of each observation to its same-calendar-week historical mean captures the epidemic's relative intensity. During growth or decline, this ratio follows a trend. Extrapolating the ratio tren | Ratio trend extrapolation for short-lag, with seasonal mean for long-lag.\n\nMechanism:\n  1. Compute target_lag_days = (target_end_date - last_obs_date).days.\n  2. Short-lag branch (target_lag_days <="}]
```

# Selected parent result

```json
{"mae": 6203.506712278893, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Ratio trend extrapolation for short-lag, with seasonal mean for long-lag.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     a. For each of the last up to 4 weeks (t = 0, 1, 2, 3 from last_obs_date),
        compute ratio_t = obs_t / seasonal_mean_t using the same
        compute_seasonal_mean function (multi-year same-calendar-week mean).
        Collect only weeks where the observation exists (within 4 days) and
        seasonal_mean_t is not None and > 0.
     b. If at least 2 valid ratios exist, assign time indices 0, 1, ..., n-1
        (oldest to newest) and fit a linear regression (np.polyfit degree 1).
        Extrapolate to time index n (one step beyond the last observed ratio).
        forecast = extrapolated_ratio * seasonal_mean_target.
     c. If fewer than 2 valid ratios, fall back to the parent's single-ratio
        method (last_obs / seasonal_mean_last * seasonal_mean_target).
     d. If seasonal_mean_target is None or 0, fall back to last_obs.
     e. Clip to max(0, forecast).
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean anchored at target_end_date (unchanged from parent).
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  The ratio of each observation to its same-calendar-week historical mean
  captures the epidemic's relative intensity. During growth or decline, this
  ratio follows a trend. Extrapolating the ratio trend (fitted over the last
  2-4 weeks) to the target week captures acceleration that a single-point ratio
  misses, improving forecasts when the epidemic trajectory is non-stationary.

Control trace (target_lag_days=14, short-lag branch):
  last_obs_date=2024-11-09, last_obs=2516, target_end_date=2024-11-23
  Ratios computed for weeks 2024-10-19, 2024-10-26, 2024-11-02, 2024-11-09.
  Linear trend fitted over these ratios, extrapolated one step forward.
  forecast = extrapolated_ratio * seasonal_mean_target (≈ 4387 from 2023-11-25).
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def compute_seasonal_mean(df, anchor_date, first_date):
    """
    Compute mean of observations within 4 days of (anchor_date - 364*k) for k=1,2,...
    Returns None if no matches found.
    """
    matches = []
    k = 1
    while True:
        anchor = anchor_date - timedelta(days=364 * k)
        anchor_ts = pd.Timestamp(anchor)

        # Stop when anchor is before the first available observation
        if anchor_ts < first_date:
            break

        # Find the observation closest to the anchor
        diffs = (df["date"] - anchor_ts).abs()
        closest_idx = diffs.idxmin()
        diff_days = diffs.iloc[closest_idx].days

        if diff_days <= 4:
            matches.append(float(df["admissions"].iloc[closest_idx]))

        k += 1

    if len(matches) == 0:
        return None
    return float(np.mean(matches))


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days
        first_date = df["date"].iloc[0]

        if target_lag_days <= 21:
            # Short-lag branch: ratio trend extrapolation
            seasonal_mean_target = compute_seasonal_mean(
                df, target_end_date, first_date
            )

            if seasonal_mean_target is not None and seasonal_mean_target > 0:
                # Compute ratios for the last up to 4 weeks
                ratios = []
                for t in range(4):
                    obs_date = last_obs_date - timedelta(days=7 * t)
                    obs_ts = pd.Timestamp(obs_date)

                    # Find observation closest to obs_date
                    diffs = (df["date"] - obs_ts).abs()
                    closest_idx = diffs.idxmin()
                    diff_days = diffs.iloc[closest_idx].days

                    if diff_days > 4:
                        continue

                    obs_val = float(df["admissions"].iloc[closest_idx])

                    # Compute seasonal mean for this date
                    sm = compute_seasonal_mean(df, obs_date, first_date)

                    if sm is not None and sm > 0:
                        ratio = obs_val / sm
                        ratios.append(ratio)

                # ratios is ordered from newest (t=0) to oldest (t=3)
                # Reverse to get oldest to newest for time indices 0, 1, ..., n-1
                ratios = ratios[::-1]
                n = len(ratios)

                if n >= 2:
                    # Fit linear trend and extrapolate one step forward
                    x = np.arange(n, dtype=float)
                    coeffs = np.polyfit(x, np.array(ratios, dtype=float), 1)
                    extrapolated_ratio = float(np.polyval(coeffs, n))
                    forecast = extrapolated_ratio * seasonal_mean_target
                else:
                    # Fall back to single-ratio method
                    seasonal_mean_last = compute_seasonal_mean(
                        df, last_obs_date, first_date
                    )
                    if seasonal_mean_last is not None and seasonal_mean_last > 0:
                        ratio = last_obs / seasonal_mean_last
                        forecast = ratio * seasonal_mean_target
                    else:
                        forecast = last_obs
            else:
                # seasonal_mean_target is None or 0, fall back to last_obs
                forecast = last_obs

            forecast = max(0.0, forecast)
        else:
            # Long-lag branch: multi-year seasonal mean (parent algorithm)
            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
                anchor_ts = pd.Timestamp(anchor)

                if anchor_ts < first_date:
                    break

                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    matches.append(float(df["admissions"].iloc[closest_idx]))

                k += 1

            if len(matches) >= 2:
                forecast = float(np.mean(matches))
            elif len(matches) == 1:
                forecast = float(matches[0])
            else:
                forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
