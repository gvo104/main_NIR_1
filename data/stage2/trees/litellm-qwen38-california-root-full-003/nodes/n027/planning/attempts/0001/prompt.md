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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 896.8571428571429, "summary": "The admissions value 52 weeks before target_end_date is the best single predictor, as influenza seasonality is highly regular year-over-year. | Seasonal Naive: Same Week Last Year\n\nMechanism: Forecast for target_end_date equals the admissions value observed\n52 weeks (364 days) prior, found by calendar-date alignment in history.csv.\n\nApplica"}, {"node_id": "n005", "status": "PASS", "mae": 508.50095238095224, "summary": "During active flu seasons, admissions follow a directional trajectory (rising toward peak or declining after peak). A linear trend fitted to the last 6 observations and extrapolated one week forward | Short-lag Linear Trend Extrapolation with Seasonal Naive Fallback\n\nMechanism:\n- When the target date is within 28 days of the last observation (short-lag),\n  fit an OLS linear regression to the last"}, {"node_id": "n012", "status": "PASS", "mae": 567.4522448979591, "summary": "The parent extrapolates one step (7 days) beyond the last observation, but the target is 14 days ahead. Correcting to extrapolate target_lag_days//7 steps will align the prediction with the actual t | Short-lag Linear Trend Extrapolation with Corrected Horizon and Seasonal Naive Fallback\n\nMechanism:\n- When the target date is within 28 days of the last observation (short-lag),\n  fit an OLS linear "}, {"node_id": "n027", "status": "PASS", "mae": 566.7570068027209, "summary": "A single point 52 weeks before target is a noisy estimate of the seasonal level. Averaging all observations within ±7 days of that anchor date reduces variance while preserving the seasonal signal,  | Seasonal Window Average for Long-Lag with Linear Trend for Short-Lag\n\nMechanism:\n- Short-lag (target_lag_days <= 28): OLS linear regression on last 6 observations\n  (minimum 3), extrapolated to the "}]
```

# Selected parent result

```json
{"mae": 566.7570068027209, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal Window Average for Long-Lag with Linear Trend for Short-Lag

Mechanism:
- Short-lag (target_lag_days <= 28): OLS linear regression on last 6 observations
  (minimum 3), extrapolated to the correct future position matching target_end_date.
  Specifically, steps = max(1, target_lag_days // 7), predict at x = n + (steps - 1).
- Long-lag (target_lag_days > 28): Compute anchor_date = target_end_date - 364 days.
  Select all history rows where |date - anchor_date| <= 7 days and take their mean.
  If no rows within ±7 days, expand to ±14 days and take the mean.
  If still no rows, fall back to the parent's seasonal naive logic: nearest row,
  mean of nearest rows on either side, or overall mean.
  For history with fewer than 53 rows, use day-of-year matching with ±10 day wrap-around.

Applicability:
- The window average reduces variance in the seasonal anchor estimate compared to
  using a single point 52 weeks prior, while preserving the seasonal signal.
- This is particularly beneficial for the 7 long-lag origins where the parent
  uses a single-point seasonal naive.

Deviation from planner direction: None. The implementation follows the direction
exactly: ±7 day window first, then ±14 day expansion, then fallback.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28 and len(df) >= 3:
        # Short-lag: linear trend extrapolation on last 6 (or fewer, min 3)
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # Corrected horizon: extrapolate to match target_end_date
        steps = max(1, target_lag_days // 7)
        predict_x = n + (steps - 1)
        prediction = intercept + slope * predict_x
    else:
        # Long-lag or insufficient data: seasonal window average
        if len(df) >= 3:
            anchor_date = target_end_date - timedelta(days=364)
            date_diff = (df["date"] - anchor_date).dt.days.abs()

            # Step 1: try ±7 days
            mask_7 = date_diff <= 7
            if mask_7.sum() >= 1:
                prediction = float(df.loc[mask_7, "admissions"].mean())
            else:
                # Step 2: expand to ±14 days
                mask_14 = date_diff <= 14
                if mask_14.sum() >= 1:
                    prediction = float(df.loc[mask_14, "admissions"].mean())
                else:
                    # Step 3: fallback to parent's logic
                    if len(df) >= 53:
                        closest_idx = date_diff.idxmin()
                        closest_diff = int(date_diff.loc[closest_idx])

                        if closest_diff <= 14:
                            prediction = float(df.loc[closest_idx, "admissions"])
                        else:
                            before = df[df["date"] < anchor_date]
                            after = df[df["date"] > anchor_date]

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
                        # Day-of-year matching with wrap-around for shorter history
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
            # Fewer than 3 rows (shouldn't occur given data ranges)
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
