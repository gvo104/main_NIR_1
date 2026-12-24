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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 567.4522448979592, "summary": "During the rising phase of flu season (Oct-Jan), a linear trend fitted to the last 6 weekly observations extrapolates 1-2 weeks ahead to capture accelerating admissions. Expected to outperform naive | Linear Trend Extrapolation on Recent Weeks for weekly California influenza\nhospital admissions.\n\nMechanism: When the gap between the last observation and target_end_date is\n<= 28 days and at least 3"}, {"node_id": "n009", "status": "PASS", "mae": 551.2821632653062, "summary": "For the 7 long-lag origins (161–203 day gaps), the single annual-analogue point is sensitive to one anomalous week. Blending it 50/50 with the mean of all same-calendar-month observations across all | Damped Trend with Seasonal-Analogue Blend for weekly California influenza\nhospital admissions.\n\nMechanism:\n- Short-gap case (gap_days <= 28, n >= 3): Fit OLS linear trend to the last\n  min(6, n) obs"}, {"node_id": "n021", "status": "PASS", "mae": 496.4974241471504, "summary": "The year-over-year ratio of admissions at the target's seasonal position versus the last observation's seasonal position captures the actual seasonal trajectory (acceleration or deceleration) better | Seasonal Ratio Scaling for weekly California influenza hospital admissions.\n\nMechanism:\n- Short-gap case (gap_days <= 28, n >= 3): Compute a year-over-year ratio\n  that captures the seasonal traject"}, {"node_id": "n044", "status": "PASS", "mae": 3505.039224882923, "summary": "Averaging year-over-year seasonal ratios computed from the last 3-4 weeks (where corresponding prior-year observations exist within 14 days) reduces sensitivity to a single anomalous reference week  | Multi-week Year-over-Year Seasonal Ratio Scaling for weekly California influenza\nhospital admissions.\n\nMechanism:\n- Short-gap case (gap_days <= 28, n >= 3): Instead of computing a single YoY\n  ratio"}]
```

# Selected parent result

```json
{"mae": 3505.039224882923, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Multi-week Year-over-Year Seasonal Ratio Scaling for weekly California influenza
hospital admissions.

Mechanism:
- Short-gap case (gap_days <= 28, n >= 3): Instead of computing a single YoY
  ratio from two points (as in the parent), this implementation computes ratios
  from the last k = min(4, n) observations. For each recent observation at date
  d_i with value v_i, it finds the observation in the full history closest to
  (d_i - 364 days) within a 14-day window. If found and its value p_i > 0, the
  ratio v_i / p_i is recorded.

    (1) If at least 2 valid ratios exist: forecast = last_obs * mean(valid_ratios)
    (2) If exactly 1 valid ratio exists: fall back to the parent's single-ratio
        logic (A = closest to target_end_date - 364 within 14 days, B = closest
        to last_obs_date - 364 within 14 days; forecast = last_obs * A/B if B > 0,
        else persistence).
    (3) If 0 valid ratios: persistence (last_obs).

  Rationale: Averaging multiple YoY ratios reduces sensitivity to a single
  anomalous reference week while preserving the seasonal trajectory signal.

- Long-gap case (gap_days > 28 or n < 3): 50/50 blend of the annual-analogue
  observation (closest to target_end_date - 364 days within 14 days) with the
  mean of all same-calendar-month observations across all available years
  (parent logic preserved unchanged).

The forecast is clipped to be nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, window_days=14):
    """Find the observation in df closest to target_date within window_days.
    Returns the admissions value or None if no observation is within the window."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=window_days):
        return float(df["admissions"].iloc[idx])
    return None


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

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Multi-week YoY ratio approach
        k = min(4, n)
        recent = df.iloc[-k:].reset_index(drop=True)

        valid_ratios = []
        for i in range(len(recent)):
            d_i = recent["date"].iloc[i]
            v_i = float(recent["admissions"].iloc[i])
            target_prior = d_i - pd.Timedelta(days=364)

            p_val = find_closest_obs(df, target_prior, window_days=14)

            if p_val is not None and p_val > 0:
                valid_ratios.append(v_i / p_val)

        if len(valid_ratios) >= 2:
            forecast = last_obs * float(np.mean(valid_ratios))
        elif len(valid_ratios) == 1:
            # Fall back to parent's single-ratio logic
            target_minus_364 = target_end_date - pd.Timedelta(days=364)
            A = find_closest_obs(df, target_minus_364, window_days=14)

            last_obs_minus_364 = last_date - pd.Timedelta(days=364)
            B = find_closest_obs(df, last_obs_minus_364, window_days=14)

            if A is not None and B is not None and B > 0:
                forecast = last_obs * (A / B)
            else:
                forecast = last_obs
        else:
            # 0 valid ratios: persistence
            forecast = last_obs
    else:
        # Long-gap: blend annual analogue with multi-year seasonal mean (parent logic)
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        analogue = find_closest_obs(df, target_minus_364, window_days=14)

        if analogue is None:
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
