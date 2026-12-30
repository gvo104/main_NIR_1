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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 360.65487021755996, "summary": "For long_lag, current data are far before target; the previous year's same calendar window predicts November, scaled by latest current level relative to previous year's corresponding spring level. | Prior-year seasonal analogue with latest-level ratio for weekly Texas influenza\nhospital admissions forecasting.\n\nMechanism:\n- Find the previous year's value at the target calendar date (target_anch"}, {"node_id": "n008", "status": "PASS", "mae": 489.91122138624394, "summary": "When the current season is in a strong upswing or downdswing, the parent's single-ratio approach assumes the current-to-prior-year ratio is constant across the season, which fails during rapid chang | Trend-projected seasonal blend for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio)\n  as in the parent.\n- Fit"}, {"node_id": "n018", "status": "PASS", "mae": 490.2469387755103, "summary": "Replacing the parent's multiplicative seasonal scaling (target_anchor × latest/recent_anchor) with additive seasonal differencing (latest + target_anchor − recent_anchor) better captures the expecte | Additive seasonal naive (seasonal differencing) for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day "}, {"node_id": "n038", "status": "PASS", "mae": 352.9120130747028, "summary": "A stable current-to-prior-year level ratio is more plausible than a constant weekly difference in flu upswings; multiplying the last observation by the prior-year target/recent week ratio should red | Multiplicative seasonal analogue for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day tolerance,\n  tr"}]
```

# Selected parent result

```json
{"mae": 352.9120130747028, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Multiplicative seasonal analogue for weekly Texas influenza hospital admissions.

Mechanism:
- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day tolerance,
  trying offsets 365, 364, 366 in order.
- Compute recent_anchor: nearest observation to (last_date - 365 days) within 7-day tolerance,
  trying offsets 365, 364, 366 in order.
- Multiplicative seasonal prediction: latest_admission * (target_anchor_value / recent_anchor_value).
  This captures the prior-year week-over-week change as a multiplicative ratio, which better
  reflects seasonal acceleration in flu upswings where the level changes proportionally
  (e.g., a 25% jump last year should scale the current level by 25%, not add a fixed amount).
- Fallbacks:
  * If recent_anchor_value == 0 (division undefined): use target_anchor_value if > 0, else latest.
  * If latest == 0 but both anchors valid with target > 0: use target_anchor_value.
  * If only target_anchor exists: use target_anchor_value when latest == 0, else latest.
  * If neither anchor exists: use latest if present, else median of all admissions.
- Clip final prediction to 0.

Control check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, latest=182, lag_days=14
  target_anchor: 2024-11-23 - 365d = 2023-11-23 -> nearest is 2023-11-25 (534)
  recent_anchor: 2024-11-09 - 365d = 2023-11-09 -> nearest is 2023-11-11 (427)
  prediction = 182 * 534 / 427 = 97188 / 427 ≈ 227.61 (matches expected ~227.6)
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


def find_anchor(df, base_date):
    """Try offsets 365, 364, 366 and return the first nearest row within 7 days."""
    for offset in (365, 364, 366):
        anchor_date = base_date - pd.Timedelta(days=offset)
        row = find_nearest_row(df, anchor_date, tolerance_days=7)
        if row is not None:
            return row
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    # Safety: only use observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Find target_anchor: nearest row to target_end_date - ~365 days
        target_anchor = find_anchor(df, target_end_date)
        # Find recent_anchor: nearest row to last_date - ~365 days
        recent_anchor = find_anchor(df, last_date)

        if target_anchor is not None and recent_anchor is not None:
            target_anchor_value = float(target_anchor["admissions"])
            recent_anchor_value = float(recent_anchor["admissions"])

            if recent_anchor_value > 0:
                if latest_admission > 0 and target_anchor_value > 0:
                    # Main multiplicative branch
                    prediction = (
                        latest_admission * target_anchor_value / recent_anchor_value
                    )
                elif target_anchor_value > 0:
                    # latest == 0 but prior-year target week had activity
                    prediction = target_anchor_value
                else:
                    # target_anchor_value == 0
                    prediction = latest_admission
            else:
                # recent_anchor_value == 0, cannot form ratio
                if target_anchor_value > 0:
                    prediction = target_anchor_value
                else:
                    prediction = latest_admission
        elif target_anchor is not None:
            target_anchor_value = float(target_anchor["admissions"])
            if latest_admission == 0 and target_anchor_value > 0:
                prediction = target_anchor_value
            else:
                prediction = latest_admission
        elif recent_anchor is not None:
            prediction = latest_admission
        else:
            prediction = float(df["admissions"].median())

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
