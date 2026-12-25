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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 12079.371428571429, "summary": "Averaging the same calendar week across all available years smooths out year-to-year magnitude variation and provides a robust seasonal baseline. Most useful when the current season's trajectory is  | Multi-year Seasonal Mean: same calendar week across all available years.\n\nMechanism:\n  For k = 1, 2, 3, ...:\n    anchor_k = target_end_date - 364*k days (preserves Saturday alignment)\n    Find the o"}, {"node_id": "n008", "status": "PASS", "mae": 6730.1537414966, "summary": "For the 28 short-lag origins (target_lag_days=14), a linear trend fitted to the last 6 weekly observations and extrapolated 2 weeks ahead captures the seasonal acceleration/deceleration that the par | Linear trend extrapolation with lag-based switching.\n\nMechanism:\n  1. Compute target_lag_days = (target_end_date - last_obs_date).days.\n  2. Short-lag branch (target_lag_days <= 21):\n     - Take the"}, {"node_id": "n018", "status": "PASS", "mae": 5950.380136054421, "summary": "Blending the 6-week linear trend prediction with the last observed value at 50/50 reduces the systematic bias of the trend component. Since the persistence baseline (MAE 6332) outperforms the full t | Trend-persistence blend for short-lag, seasonal mean for long-lag.\n\nMechanism:\n  1. Compute target_lag_days = (target_end_date - last_obs_date).days.\n  2. Short-lag branch (target_lag_days <= 21):\n "}, {"node_id": "n039", "status": "PASS", "mae": 6098.149714285714, "summary": "During flu season the same calendar week from the prior year provides a level anchor for where the season typically is at this point. The parent's short-lag branch discards this signal entirely. Ble | Seasonal anchor blend for short-lag origins.\n\nMechanism:\n  1. Compute target_lag_days = (target_end_date - last_obs_date).days.\n  2. Short-lag branch (target_lag_days <= 21):\n     a. Compute the par"}]
```

# Selected parent result

```json
{"mae": 6098.149714285714, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal anchor blend for short-lag origins.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     a. Compute the parent's trend-persistence blend:
        - Take the last min(6, len(df)) observations.
        - Fit y = a + b*x via numpy.polyfit where x[i] = i - (n-1)
          (last obs has x=0, oldest in window has x=-(n-1)).
        - Extrapolate to x_future = target_lag_days / 7.0 for trend_pred.
        - parent_blend = 0.5 * trend_pred + 0.5 * last_obs.
     b. Compute seasonal anchor: anchor = target_end_date - 364 days.
        Search history for the row with date closest to anchor within 4 days.
     c. If found and its admissions > 0:
        forecast = 0.4 * parent_blend + 0.6 * seasonal_val.
        Otherwise: forecast = parent_blend (unchanged).
     d. Clip to max(0, forecast).
     Fallback: if fewer than 3 observations, use last_obs directly.
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean: anchor at target_end_date - 364*k for k=1,2,...
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  During flu season, the same calendar week from the prior year provides a
  level anchor for where the season typically is at this point. The parent's
  short-lag trend-persistence blend can under-extrapolate a convex
  acceleration phase (early flu season). Blending with the prior-year
  same-week value (weight 0.4 parent / 0.6 seasonal) anchors the forecast
  to the seasonal magnitude, reducing MAE when the season is in a
  growth/acceleration phase.

  For long-lag origins (>21 days), recent observations are too stale, so the
  multi-year seasonal mean is retained as a robust fallback.

Deviation note:
  The seasonal anchor uses exactly 364 days (52 weeks) rather than 365 to
  align to the same day-of-week in the prior year, which is important for
  weekly data. The search tolerance is 4 days to handle minor date
  misalignments.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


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
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 21:
            # Short-lag branch: trend-persistence blend + seasonal anchor
            n_points = min(6, len(df))
            recent = df.iloc[-n_points:].reset_index(drop=True)

            if len(recent) < 3:
                # Fallback: use last observation directly
                forecast = float(recent["admissions"].iloc[-1])
            else:
                # x[i] = i - (n_points - 1), so last obs has x=0
                x = np.arange(n_points, dtype=float) - (n_points - 1)
                y = recent["admissions"].values.astype(float)

                # Fit linear: y = a + b*x
                coeffs = np.polyfit(x, y, 1)  # returns [b, a]
                b, a = coeffs[0], coeffs[1]

                # Extrapolate to x_future = target_lag_days / 7.0
                x_future = target_lag_days / 7.0
                trend_pred = a + b * x_future

                # Last observed value
                last_obs = float(recent["admissions"].iloc[-1])

                # Parent's 50/50 blend
                parent_blend = 0.5 * trend_pred + 0.5 * last_obs

                # Seasonal anchor: target_end_date - 364 days
                anchor = target_end_date - timedelta(days=364)
                anchor_ts = pd.Timestamp(anchor)

                # Search for the row closest to anchor within 4 days
                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    seasonal_val = float(df["admissions"].iloc[closest_idx])
                    if seasonal_val > 0:
                        forecast = 0.4 * parent_blend + 0.6 * seasonal_val
                    else:
                        forecast = parent_blend
                else:
                    # No row within 4 days of anchor: use parent blend unchanged
                    forecast = parent_blend

                forecast = max(0.0, float(forecast))
        else:
            # Long-lag branch: multi-year seasonal mean
            first_date = df["date"].iloc[0]

            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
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

            # Determine forecast based on number of matches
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
