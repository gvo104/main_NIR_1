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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 6332.714285714285, "summary": "Most recent observation approximates the target when the horizon is short (14 days). During seasonal onset the series is rising, so this underestimates but provides a valid lower-bound anchor. For l | Naive last-observation model for weekly US influenza hospital admissions.\n\nMechanism: The forecast is simply the most recent observed admissions value\nfrom history.csv. During seasonal onset (short-"}, {"node_id": "n004", "status": "PASS", "mae": 9213.828571428572, "summary": "Influenza admissions are strongly seasonal, and the 52-week-prior target week is a released, date-specific signal that the last-observation parent discards. This should improve MAE especially on lon | Prior-year same-week seasonal anchor for weekly US influenza hospital admissions.\n\nMechanism: Influenza admissions are strongly seasonal. The 52-week-prior target\nweek is a date-specific signal that"}, {"node_id": "n011", "status": "PASS", "mae": 6428.557142857143, "summary": "For multi-month target lags, the 52-week target week is the correct seasonal phase, but the raw prior-year value discards the observed current-season intensity. Scaling the prior-year target by the  | Long-lag prior-year trajectory scaled by current same-date level.\n\nMechanism: For multi-month target lags (target_lag_days > 105), the 52-week\nprior target week provides the correct seasonal phase, "}, {"node_id": "n024", "status": "PASS", "mae": 6616.653741496599, "summary": "During seasonal onset the series has strong positive momentum. A linear OLS fit on the last 6 weeks extrapolated to target_end_date captures this trend and should reduce MAE on the 28 short-lag (14- | Short-lag linear trend extrapolation with long-lag seasonal scaling.\n\nMechanism:\n- Short-lag (target_lag_days <= 105): Fit OLS y = a + b*x on the last min(6, len)\n  rows where x is the 0-indexed wee"}]
```

# Selected parent result

```json
{"mae": 6616.653741496599, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Short-lag linear trend extrapolation with long-lag seasonal scaling.

Mechanism:
- Short-lag (target_lag_days <= 105): Fit OLS y = a + b*x on the last min(6, len)
  rows where x is the 0-indexed week offset from the first row in the window.
  Extrapolate to x = (target_end_date - first_of_window_date).days / 7.
  This captures the strong positive momentum during seasonal onset, which the
  flat latest-observation baseline systematically underestimates.
- Long-lag (target_lag_days > 105): Use the parent's seasonal scaling approach:
  find the 52-week prior value for target_end_date, scale by a damped ratio
  of latest observation to prior-year same-date value.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. If empty, prediction = 0.
4. Compute target_lag_days = (target_end_date - latest_date).days.
5. If target_lag_days <= 105:
   a. Take last min(6, len(df)) rows sorted by date.
   b. Fit OLS y = a + b*x where x is 0-indexed week offset.
   c. Extrapolate to x = (target_end_date - first_of_window_date).days / 7.
   d. prediction = a + b * x_extrap.
   e. Fallback: if fewer than 2 rows, use latest_val.
   f. Clip to >= 0.
6. If target_lag_days > 105:
   a. Compute seasonal_val (52-week anchor).
   b. Compute prior_val at latest_date - 52 weeks.
   c. ratio = latest_val / prior_val (or 1 if unavailable).
   d. factor = 1 + 0.5 * clamp(ratio - 1, -1, 1).
   e. prediction = seasonal_val * factor.
7. Clip to >= 0 and write prediction.json.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import pandas as pd
import numpy as np


def find_value_near_date(df, target_date, max_days=7):
    """Find admissions value at exact date or nearest within max_days."""
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])
    day_diff = (df["date"] - target_date).dt.days.abs()
    candidates = df[day_diff <= max_days]
    if not candidates.empty:
        best_idx = day_diff[candidates.index].idxmin()
        return float(df.loc[best_idx, "admissions"])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        # Latest observation
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"].idxmax(), "admissions"])

        # Compute target lag in days
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 105:
            # Short-lag branch: OLS linear trend extrapolation
            n_window = min(6, len(df))
            window = df.tail(n_window).reset_index(drop=True)

            if len(window) < 2:
                prediction = latest_val
            else:
                # x is 0-indexed week offset from first of these rows
                x = np.arange(len(window), dtype=float)
                y = window["admissions"].values.astype(float)

                # OLS: y = a + b*x
                x_mean = x.mean()
                y_mean = y.mean()
                ss_xx = np.sum((x - x_mean) ** 2)
                ss_xy = np.sum((x - x_mean) * (y - y_mean))

                if ss_xx > 0:
                    b = ss_xy / ss_xx
                    a = y_mean - b * x_mean
                else:
                    a = y_mean
                    b = 0.0

                # Extrapolate to target
                first_of_window_date = window["date"].iloc[0]
                x_extrap = (target_end_date - first_of_window_date).days / 7.0

                prediction = a + b * x_extrap

            # Clip to nonnegative
            prediction = max(0.0, float(prediction))
        else:
            # Long-lag branch: seasonal scaling (from parent)
            anchor_date = target_end_date - timedelta(weeks=52)
            seasonal_val = find_value_near_date(df, anchor_date, max_days=7)

            if seasonal_val is None:
                lower = target_end_date - timedelta(weeks=56)
                upper = target_end_date - timedelta(weeks=48)
                win = df[(df["date"] >= lower) & (df["date"] <= upper)]
                if not win.empty:
                    seasonal_val = float(win["admissions"].median())
                else:
                    seasonal_val = latest_val

            prior_date = latest_date - timedelta(weeks=52)
            prior_val = find_value_near_date(df, prior_date, max_days=7)

            if prior_val is not None and np.isfinite(prior_val) and prior_val > 0:
                ratio = latest_val / prior_val
            else:
                ratio = 1.0

            factor = 1.0 + 0.5 * min(1.0, max(-1.0, ratio - 1.0))
            prediction = seasonal_val * factor

            prediction = max(0.0, float(prediction))

    # Ensure finite
    if not np.isfinite(prediction):
        if not df.empty:
            prediction = float(df.loc[df["date"].idxmax(), "admissions"])
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
