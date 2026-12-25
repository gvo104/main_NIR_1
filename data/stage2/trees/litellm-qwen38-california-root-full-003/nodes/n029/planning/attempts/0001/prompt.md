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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 896.8571428571429, "summary": "The admissions value 52 weeks before target_end_date is the best single predictor, as influenza seasonality is highly regular year-over-year. | Seasonal Naive: Same Week Last Year\n\nMechanism: Forecast for target_end_date equals the admissions value observed\n52 weeks (364 days) prior, found by calendar-date alignment in history.csv.\n\nApplica"}, {"node_id": "n005", "status": "PASS", "mae": 508.50095238095224, "summary": "During active flu seasons, admissions follow a directional trajectory (rising toward peak or declining after peak). A linear trend fitted to the last 6 observations and extrapolated one week forward | Short-lag Linear Trend Extrapolation with Seasonal Naive Fallback\n\nMechanism:\n- When the target date is within 28 days of the last observation (short-lag),\n  fit an OLS linear regression to the last"}, {"node_id": "n013", "status": "PASS", "mae": 511.4208163265307, "summary": "During active flu seasons, pure trend extrapolation can overshoot (if near peak) or undershoot (if still rising toward a high peak). Blending the corrected trend prediction with the seasonal naive v | Blend Corrected Trend with Seasonal Naive Anchor\n\nMechanism:\n- Short-lag branch (target within 28 days of last observation, >= 3 rows):\n  1. Fit OLS linear regression to the last 6 observations (min"}, {"node_id": "n029", "status": "PASS", "mae": 519.4091193877553, "summary": "Linear trend extrapolation overshoots when the series is decelerating near a seasonal peak. A damping factor φ=0.85 reduces the effective multi-step slope by ~21% for a 2-week horizon, preventing ov | Damped Trend Extrapolation (φ=0.85) blended with Seasonal Naive Anchor\n\nMechanism:\n- Short-lag branch (target within 28 days of last observation, >= 3 rows):\n  1. Fit OLS linear regression to the la"}]
```

# Selected parent result

```json
{"mae": 519.4091193877553, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Damped Trend Extrapolation (φ=0.85) blended with Seasonal Naive Anchor

Mechanism:
- Short-lag branch (target within 28 days of last observation, >= 3 rows):
  1. Fit OLS linear regression to the last 6 observations (minimum 3).
  2. Compute damped trend prediction: steps = target_lag_days // 7,
     x_pred = (n - 1) + sum(phi**k for k in 1..steps) where phi = 0.85.
     This reduces the effective multi-step slope, preventing overshoot
     when the series is decelerating near a seasonal peak.
     For steps=0, x_pred = n-1 (prediction equals last observation).
  3. Compute seasonal naive: find the row closest to target_end_date - 364 days
     with ±14 day tolerance.
  4. If seasonal row found: prediction = 0.5 * trend_pred + 0.5 * seasonal_naive.
     If not found: use pure trend prediction.
  5. If fewer than 3 rows for trend: use seasonal naive alone; if no seasonal
     match, use mean of all rows.

- Long-lag branch (target more than 28 days from last observation):
  Seasonal naive with ±14 day tolerance, falling back to interpolation between
  nearest rows, day-of-year matching, or overall mean (same as parent).

Applicability:
- During active flu seasons, pure trend extrapolation can overshoot (near peak)
  or undershoot (still rising toward a high peak). The damping factor φ=0.85
  reduces the effective multi-step slope by ~21% for a 2-week horizon,
  preventing overshoot while preserving directional signal. The seasonal naive
  provides a robust anchor from prior-year intensity. The 50/50 blend hedges
  against both over- and under-prediction from either method alone.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def find_seasonal_naive(df, target_end_date):
    """Find the seasonal naive value: row closest to target - 364 days, ±14 day tolerance.
    Returns None if no row is within tolerance."""
    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) == 0:
        return None

    date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
    closest_idx = date_diff_days.idxmin()
    closest_diff = int(date_diff_days.loc[closest_idx])

    if closest_diff <= 14:
        return float(df.loc[closest_idx, "admissions"])
    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28 and len(df) >= 3:
            # Short-lag: damped trend + seasonal naive blend
            n = min(6, len(df))
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n, dtype=float)

            # OLS: y = intercept + slope * x
            slope, intercept = np.polyfit(x, y, 1)

            # Damped trend: account for actual multi-week lag with damping
            steps = max(0, target_lag_days // 7)
            phi = 0.85
            if steps == 0:
                x_pred = n - 1
            else:
                damped_sum = sum(phi**k for k in range(1, steps + 1))
                x_pred = (n - 1) + damped_sum

            trend_pred = intercept + slope * x_pred

            # Seasonal naive anchor
            seasonal_naive = find_seasonal_naive(df, target_end_date)

            if seasonal_naive is not None:
                prediction = 0.5 * trend_pred + 0.5 * seasonal_naive
            else:
                prediction = trend_pred

        elif target_lag_days <= 28 and len(df) < 3:
            # Fewer than 3 rows: use seasonal naive or mean
            seasonal_naive = find_seasonal_naive(df, target_end_date)
            if seasonal_naive is not None:
                prediction = seasonal_naive
            else:
                prediction = float(df["admissions"].mean())

        else:
            # Long-lag: seasonal naive (same logic as parent)
            if len(df) >= 3:
                seasonal_naive = find_seasonal_naive(df, target_end_date)
                if seasonal_naive is not None:
                    prediction = seasonal_naive
                elif len(df) >= 53:
                    # No row within ±14 days: interpolate between nearest rows
                    target_minus_52w = target_end_date - timedelta(days=364)
                    before = df[df["date"] < target_minus_52w]
                    after = df[df["date"] > target_minus_52w]

                    if len(before) > 0 and len(after) > 0:
                        val_before = float(before.iloc[-1]["admissions"])
                        val_after = float(after.iloc[0]["admissions"])
                        prediction = (val_before + val_after) / 2.0
                    elif len(before) > 0:
                        prediction = float(before.iloc[-1]["admissions"])
                    elif len(after) > 0:
                        prediction = float(after.iloc[0]["admissions"])
                    else:
                        prediction = float(df["admissions"].mean())
                else:
                    # Fallback for shorter history: day-of-year matching with wrap-around
                    target_doy = target_end_date.dayofyear
                    df_doy = df["date"].dt.dayofyear
                    doy_diff = (df_doy - target_doy).abs()
                    doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                    mask = doy_diff_wrapped <= 10
                    if mask.sum() > 0:
                        prediction = float(df.loc[mask, "admissions"].mean())
                    else:
                        prediction = float(df["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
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

# Planning diagnostic
{"path": [{"mae": 508.50095238095224, "node_id": "n005"}, {"mae": 511.4208163265307, "node_id": "n013"}, {"mae": 519.4091193877553, "node_id": "n029"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
