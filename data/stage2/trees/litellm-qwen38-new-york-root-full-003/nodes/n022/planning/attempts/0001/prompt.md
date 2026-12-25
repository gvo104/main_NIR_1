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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 532.7142857142857, "summary": "Same calendar week last year provides a direct seasonal reference; most accurate when no recent in-season data exists (long lag) and a reasonable baseline in short lag. | Annual Analogue (same week last year) forecasting for NY influenza hospital admissions.\n\nMechanism: Compute ref_date = target_end_date - 364 days. Find the row in history\nwhose date is closest to re"}, {"node_id": "n004", "status": "PASS", "mae": 503.9142857142857, "summary": "When the last observation is within 28 days of the target, the mean of the last 3 weeks captures the current level far better than a 52-week-old analogue. For longer lags the annual analogue remains | Lag-aware recent/seasonal hybrid forecasting for NY influenza hospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n- If lag_days <= 28: the most recen"}, {"node_id": "n010", "status": "PASS", "mae": 349.74285714285713, "summary": "For 14-day lag origins (28 of 35), the most recent observation is a stronger predictor than the mean of the last 3 weeks. Influenza admissions trend sharply (e.g., 7→0→5→7→15→55 in the short_lag cas | Persistence for short-lag branch, annual analogue for long-lag branch.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n- If lag_days <= 28: use the last observed valu"}, {"node_id": "n022", "status": "PASS", "mae": 334.03985365764856, "summary": "The last observed value (persistence) captures current level but discards the expected seasonal acceleration. Scaling it by last year's week-over-week growth rate at this point in the season project | Seasonal momentum for short-lag, annual analogue for long-lag.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n- If lag_days <= 28 (short-lag branch):\n  a) Compute re"}]
```

# Selected parent result

```json
{"mae": 334.03985365764856, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal momentum for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 (short-lag branch):
  a) Compute ref_target = target_end_date - 364 days; find the history row
     closest to ref_target within ±14 days → seasonal_target.
  b) Compute ref_last = last_obs_date - 364 days; find the history row
     closest to ref_last within ±14 days → seasonal_last.
  c) If both found and seasonal_last > 0: growth = seasonal_target / seasonal_last;
     forecast = last_value * growth.
  d) Fallback: if either seasonal reference is missing or seasonal_last == 0,
     use persistence (last_value).
- If lag_days > 28 (long-lag branch): annual analogue logic (same as parent).
  ref_date = target_end_date - 364 days; closest row within ±14 days;
  fallback to month median, then overall median.

Rationale: In the short-lag case, influenza admissions often show seasonal
acceleration. Pure persistence underestimates the target when the season is
ramping. Scaling by last year's week-over-week growth at the same point in
the season captures this momentum. Example: last value 55, last year same
point 88→178, growth ≈ 2.02, forecast ≈ 111 (between persistence 55 and
seasonal target 178).

Applicability: 28 of 35 validation origins have a 14-day lag (short-lag
branch). The seasonal momentum correction is expected to improve MAE on
these origins where admissions are ramping and the raw last value
underestimates the target.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the admissions value of the row in df closest to target_date
    within tolerance_days. Returns None if no row is within tolerance."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = date_diffs[mask].idxmin()
        return float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Compute lag between last observation and target
    last_date = df["date"].max()
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: seasonal momentum
        last_value = float(df["admissions"].iloc[-1])

        # Find seasonal reference at target week (last year)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest(df, ref_target, tolerance_days=14)

        # Find seasonal reference at last-obs week (last year)
        ref_last = last_date - pd.Timedelta(days=364)
        seasonal_last = find_closest(df, ref_last, tolerance_days=14)

        if (
            seasonal_target is not None
            and seasonal_last is not None
            and seasonal_last > 0
        ):
            growth = seasonal_target / seasonal_last
            forecast = last_value * growth
        else:
            # Fallback: persistence
            forecast = last_value
    else:
        # Long-lag branch: annual analogue (same as parent)
        ref_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback 1: median of rows in same calendar month and year as ref_date
            ref_month = ref_date.month
            ref_year = ref_date.year
            month_mask = (df["date"].dt.month == ref_month) & (
                df["date"].dt.year == ref_year
            )
            if month_mask.any():
                forecast = float(df.loc[month_mask, "admissions"].median())
            else:
                # Fallback 2: overall median of history
                forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
