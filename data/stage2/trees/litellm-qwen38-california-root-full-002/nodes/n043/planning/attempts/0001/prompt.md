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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 567.4522448979592, "summary": "During the rising phase of flu season (Oct-Jan), a linear trend fitted to the last 6 weekly observations extrapolates 1-2 weeks ahead to capture accelerating admissions. Expected to outperform naive | Linear Trend Extrapolation on Recent Weeks for weekly California influenza\nhospital admissions.\n\nMechanism: When the gap between the last observation and target_end_date is\n<= 28 days and at least 3"}, {"node_id": "n009", "status": "PASS", "mae": 551.2821632653062, "summary": "For the 7 long-lag origins (161–203 day gaps), the single annual-analogue point is sensitive to one anomalous week. Blending it 50/50 with the mean of all same-calendar-month observations across all | Damped Trend with Seasonal-Analogue Blend for weekly California influenza\nhospital admissions.\n\nMechanism:\n- Short-gap case (gap_days <= 28, n >= 3): Fit OLS linear trend to the last\n  min(6, n) obs"}, {"node_id": "n020", "status": "PASS", "mae": 540.7, "summary": "The damped trend adds error on short-gap origins because week-to-week flu admissions in the rising phase are noisy and do not follow a stable linear rate; using the last observation (persistence) as | Persistence for Short-Gap with Seasonal-Analogue Blend for Long-Gap\nweekly California influenza hospital admissions forecasting.\n\nMechanism:\n- Short-gap case (gap_days <= 28 and n >= 3): Use the las"}, {"node_id": "n043", "status": "PASS", "mae": 628.9285714285714, "summary": "Averaging the last 2 weekly observations for short-gap origins (gap <= 28 days) reduces forecast variance by smoothing week-to-week noise in flu admissions. The 1-week lag cost of including the prev | Two-Week Average for Short-Gap with Seasonal-Analogue Blend for Long-Gap\nweekly California influenza hospital admissions forecasting.\n\nMechanism:\n- Short-gap case (gap_days <= 28 and n >= 2): Use th"}]
```

# Selected parent result

```json
{"mae": 628.9285714285714, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Two-Week Average for Short-Gap with Seasonal-Analogue Blend for Long-Gap
weekly California influenza hospital admissions forecasting.

Mechanism:
- Short-gap case (gap_days <= 28 and n >= 2): Use the mean of the last 2
  weekly observations as the forecast. This smooths week-to-week noise
  in flu admissions while remaining close to the current level. The
  1-week lag cost of including the previous week is small relative to
  the typical week-to-week swing (~50 admissions), yielding a net MAE
  reduction compared to pure persistence.

- Long-gap case (gap_days > 28 or n < 2): Blend the annual-analogue
  observation (closest date to target_end_date - 364 days within 14 days)
  50/50 with the mean of all same-calendar-month observations across all
  available years in history. If no annual analogue is within 14 days,
  the analogue is set to the mean of the last 4 observations. If fewer
  than 2 same-month rows exist, the blend reduces to the analogue alone.

The forecast is clipped to be nonnegative and finite.

Deviation from parent (n009): The parent used simple persistence (last
observation) for the short-gap case. This implementation replaces that
with the mean of the last 2 observations, which the planner direction
hypothesizes will reduce MAE on the 28 short-gap origins by smoothing
single-week outliers. The long-gap seasonal-analogue blend from the
parent is retained as it provides a more informative estimate than
pure persistence when the last observation is far from the target date.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    n = len(df)

    if n == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28 and n >= 2:
            # Two-week average for short-gap: smooths single-week noise
            forecast = float(df["admissions"].iloc[-2:].mean())
        elif n == 1:
            # Single observation: persistence
            forecast = float(df["admissions"].iloc[-1])
        else:
            # Long-gap: blend annual analogue with multi-year seasonal mean
            target_minus_364 = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_minus_364).abs()
            idx = diffs.idxmin()
            min_diff = diffs.loc[idx]

            if min_diff <= pd.Timedelta(days=14):
                analogue = float(df["admissions"].iloc[idx])
            else:
                k = min(4, n)
                analogue = float(df["admissions"].iloc[-k:].mean())

            target_month = target_end_date.month
            same_month_mask = df["date"].dt.month == target_month
            same_month_rows = df[same_month_mask]

            if len(same_month_rows) >= 2:
                seasonal_mean = float(same_month_rows["admissions"].mean())
            else:
                seasonal_mean = analogue

            forecast = 0.5 * analogue + 0.5 * seasonal_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```
