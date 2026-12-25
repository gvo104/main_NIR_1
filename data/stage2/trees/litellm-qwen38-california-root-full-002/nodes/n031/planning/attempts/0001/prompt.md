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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "The most recent observation is the best single predictor when the gap to target is small (14 days), as short-term level persistence dominates over seasonal change. Expected to be accurate for the 28 | Naive Last Observation with Long-Lag Fallback for weekly California influenza\nhospital admissions forecasting.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the most recent observation as the foreca"}, {"node_id": "n006", "status": "PASS", "mae": 465.69714285714286, "summary": "When the most recent two weeks show a consistent direction, adding a small trend component (beta=0.3) to the last observation captures momentum that pure persistence misses, reducing MAE on the 28 s | Trend-adjusted last observation for short-lag forecasting of weekly California\ninfluenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): If at least 2 observations are available,\n  fo"}, {"node_id": "n014", "status": "PASS", "mae": 454.5450995653339, "summary": "The flu season's week-to-week progression follows a similar multiplicative shape each year. Scaling the current level by the ratio of last year's target-week to last year's current-week captures sea | Seasonal ratio scaling for short-lag forecasting of weekly California\ninfluenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days):\n  a) Compute last_year_target = target_end_date - 364 d"}, {"node_id": "n031", "status": "PASS", "mae": 460.4772424224767, "summary": "For the seven long-lag origins (161-203 day gaps), the parent uses only last year's target week and discards current level. When the recent level is above the same prior-year period, the target-week | Bounded current-amplitude adjusted annual analogue for long-lag forecasting\nof weekly California influenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): Same as parent - seasonal ra"}]
```

# Selected parent result

```json
{"mae": 460.4772424224767, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Bounded current-amplitude adjusted annual analogue for long-lag forecasting
of weekly California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Same as parent - seasonal ratio scaling blended
  with trend.
- Long-lag (gap > 28 days):
  a) Find the annual analogue: target_end_date - 364 days, closest row within
     14 days.
  b) Compute current_anchor = median of last 4 observations (or last if <4).
  c) Find prior_current: closest row to (last_date - 364 days) within 28 days.
  d) If analogue and prior_current both exist and prior_current > 0:
     scale = clip(current_anchor / prior_current, 0.7, 1.5)
     adjusted = analogue * scale
     forecast = 0.75 * adjusted + 0.25 * current_anchor
  e) If prior_current missing or zero: forecast = analogue (or current_anchor
     if analogue also missing).
  f) If analogue missing: fallback to current_anchor.

Rationale: For the seven long-lag origins (161-203 day gaps), the parent uses
only last year's target week and discards current level. When the recent level
is above the same prior-year period, the target-week amplitude is likely
amplified; a bounded multiplicative adjustment of the annual analogue, blended
with the recent median, should reduce systematic under-forecast on elevated
seasons and remains close to the parent when current/prior level ratio is near 1.

Control check: With last=151 (2024-04-27), target=2024-11-16, gap=203 days:
  analogue_date = 2023-11-18, analogue = 360
  current_anchor = median(150, 178, 154, 151) = 152.5
  prior_current_date = 2023-04-29, prior_current = 26
  scale = min(1.5, max(0.7, 152.5/26)) = min(1.5, 5.865) = 1.5
  adjusted = 360 * 1.5 = 540
  forecast = 0.75*540 + 0.25*152.5 = 443.125
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=21):
    """Find the admissions value in df closest to target_date within max_days.

    Returns None if no row is within max_days of target_date.
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df.loc[min_diff_idx, "admissions"])
    return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: seasonal ratio + trend blend (same as parent)

        # Compute trend component
        if len(df) >= 2:
            prev_admissions = float(df["admissions"].iloc[-2])
            trend_fc = last_admissions + 0.3 * (last_admissions - prev_admissions)
        else:
            trend_fc = last_admissions

        # Compute seasonal ratio component
        last_year_target = target_end_date - pd.Timedelta(days=364)
        last_year_current = last_date - pd.Timedelta(days=364)

        ly_target_val = find_closest_value(df, last_year_target, max_days=21)
        ly_current_val = find_closest_value(df, last_year_current, max_days=21)

        if (
            ly_target_val is not None
            and ly_current_val is not None
            and ly_current_val > 0
        ):
            ratio = ly_target_val / ly_current_val
            seasonal_fc = last_admissions * ratio
            forecast = 0.6 * seasonal_fc + 0.4 * trend_fc
        else:
            # Fallback: either last-year row not found or zero denominator
            forecast = trend_fc
    else:
        # Long-lag: bounded current-amplitude adjusted annual analogue

        # Step 1: Find annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            analogue = float(df.loc[min_diff_idx, "admissions"])
        else:
            analogue = None

        # Step 2: Compute current_anchor (median of last 4)
        n = len(df)
        if n >= 4:
            current_anchor = float(df["admissions"].iloc[-4:].median())
        elif n >= 1:
            current_anchor = last_admissions
        else:
            current_anchor = 0.0

        # Step 3: Find prior_current (closest to last_date - 364 days within 28 days)
        prior_current_date = last_date - pd.Timedelta(days=364)
        prior_current = find_closest_value(df, prior_current_date, max_days=28)

        # Step 4: Apply bounded adjustment
        if analogue is not None and prior_current is not None and prior_current > 0:
            scale = min(1.5, max(0.7, current_anchor / prior_current))
            adjusted = analogue * scale
            forecast = 0.75 * adjusted + 0.25 * current_anchor
        elif analogue is not None:
            # prior_current missing or zero, use raw analogue
            forecast = analogue
        else:
            # analogue missing, use current_anchor
            forecast = current_anchor

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
