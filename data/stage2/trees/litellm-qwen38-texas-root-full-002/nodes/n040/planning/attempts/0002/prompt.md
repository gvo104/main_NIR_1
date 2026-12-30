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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 360.65487021755996, "summary": "For long_lag, current data are far before target; the previous year's same calendar window predicts November, scaled by latest current level relative to previous year's corresponding spring level. | Prior-year seasonal analogue with latest-level ratio for weekly Texas influenza\nhospital admissions forecasting.\n\nMechanism:\n- Find the previous year's value at the target calendar date (target_anch"}, {"node_id": "n008", "status": "PASS", "mae": 489.91122138624394, "summary": "When the current season is in a strong upswing or downdswing, the parent's single-ratio approach assumes the current-to-prior-year ratio is constant across the season, which fails during rapid chang | Trend-projected seasonal blend for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio)\n  as in the parent.\n- Fit"}, {"node_id": "n019", "status": "PASS", "mae": 479.3184941135167, "summary": "For origins with lag > 100 days, the ratio of current level to prior-year level is an unreliable predictor of the ratio at the target date because seasonal dynamics shift over months. Damping the ra | Damped ratio for long-lag seasonal prediction of weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio) as in the p"}, {"node_id": "n040", "status": "PASS", "mae": 442.7482612850875, "summary": "The parent's 50/50 OLS-trend blend (short lag) and ratio damping (long lag) both degrade MAE relative to the pure seasonal ratio (n003 MAE 360.65 vs n019 MAE 479.32). Replacing the single-week ratio | Smoothed-ratio seasonal prediction without trend blend or damping for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Load history, sort by date, filter to dates <= target_end_date.\n- Find"}]
```

# Selected parent result

```json
{"mae": 442.7482612850875, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Smoothed-ratio seasonal prediction without trend blend or damping for weekly Texas influenza hospital admissions.

Mechanism:
- Load history, sort by date, filter to dates <= target_end_date.
- Find target_anchor: nearest row to (target_end_date - 365) within ±14 days; expand to ±28 if needed; fallback to median of all admissions.
- Compute smoothed ratio: take the last min(3, n) rows. For each, find its prior-year counterpart (date - 365, within ±7 days).
  If >= 2 counterparts found: ratio = mean(current values) / mean(counterpart values).
  If exactly 1 counterpart: ratio = that row's value / its counterpart value.
  If 0 counterparts: ratio = None.
- If ratio is valid (finite, in [0.1, 5.0]): prediction = target_anchor_value * ratio.
- Otherwise: prediction = target_anchor_value.
- No damping, no trend blend, regardless of lag_days.
- Clip to max(0, prediction).

Deviation from parent (n019):
- Removed OLS trend blend (50/50 for short lag) which degraded MAE (n003 MAE 360.65 vs n019 MAE 479.32).
- Removed ratio damping for long lag which biased predictions toward prior-year level.
- Replaced single-week ratio with 3-week smoothed ratio to reduce noise while preserving signal.

Check trace (short_lag case):
  last_date=2024-11-09, target_end=2024-11-23, lag=14 days
  target_anchor: nearest to 2023-11-23 -> 2023-11-25 (534)
  Last 3 rows: (2024-11-09, 182), (2024-11-02, 95), (2024-10-26, 63)
  Prior-year counterparts found for all 3 (within ±7 days of date-365)
  ratio = mean(182, 95, 63) / mean(c1, c2, c3)
  prediction = 534 * ratio (finite nonnegative)
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        # Step 1: Find target_anchor
        target_anchor_value = None
        for tolerance in (14, 28):
            target_date = target_end_date - pd.Timedelta(days=365)
            row = find_nearest_row(df, target_date, tolerance_days=tolerance)
            if row is not None:
                target_anchor_value = float(row["admissions"])
                break

        if target_anchor_value is None:
            # Fallback: median of all admissions
            target_anchor_value = float(df["admissions"].median())

        # Step 2: Compute smoothed ratio from last min(3, n) rows
        n = len(df)
        window_size = min(3, n)
        recent = df.iloc[-window_size:].reset_index(drop=True)

        current_values = []
        counterpart_values = []

        for i in range(len(recent)):
            row_date = recent["date"].iloc[i]
            row_adm = float(recent["admissions"].iloc[i])
            prior_year_date = row_date - pd.Timedelta(days=365)
            counterpart = find_nearest_row(df, prior_year_date, tolerance_days=7)
            if counterpart is not None:
                current_values.append(row_adm)
                counterpart_values.append(float(counterpart["admissions"]))

        n_counterparts = len(counterpart_values)

        if n_counterparts >= 2:
            mean_current = float(np.mean(current_values))
            mean_counterpart = float(np.mean(counterpart_values))
            if mean_counterpart > 0:
                ratio = mean_current / mean_counterpart
            else:
                ratio = None
        elif n_counterparts == 1:
            if counterpart_values[0] > 0:
                ratio = current_values[0] / counterpart_values[0]
            else:
                ratio = None
        else:
            ratio = None

        # Step 3: Apply ratio or fallback to anchor
        if ratio is not None and np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
            prediction = target_anchor_value * ratio
        else:
            prediction = target_anchor_value

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
