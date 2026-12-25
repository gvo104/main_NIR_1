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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 896.8571428571429, "summary": "The value from the same week last year (target_end_date minus 364 days) captures seasonal peak magnitude. Most accurate when target falls in flu season (Nov-Feb) and the current season resembles the | Annual Analogue (52-week prior) forecasting for weekly California influenza hospital admissions.\n\nMechanism: The value from the same week last year (target_end_date minus 364 days)\ncaptures seasonal"}, {"node_id": "n005", "status": "PASS", "mae": 911.6857142857143, "summary": "For long-lag origins where the latest observation is many months before the target, one 52-week analogue can overfit a single season; taking the median of all available prior-year rows near the targ | Multi-year same-week seasonal median for stale targets.\n\nMechanism: When the latest observation is more than 60 days before the target\n(long-lag origins), a single 52-week analogue can overfit one s"}, {"node_id": "n012", "status": "PASS", "mae": 530.8571428571429, "summary": "For the 28 origins with 14-day gaps, the latest released admission is a current-season signal that the parent's 52-week analogue discards. Using persistence for gap<=60 should lower MAE on short-lag | Short-lag persistence for fresh targets.\n\nMechanism: When the gap between the last released observation and the target\nend date is <= 60 days, the latest admission is a current-season signal that\na "}, {"node_id": "n027", "status": "PASS", "mae": 531.9428571428572, "summary": "In the 28 short-lag origins, occasional single-week spikes (a week much higher than surrounding weeks) inflate the persistence forecast and increase MAE. Capping the last value at 2x the median of t | Spike-capped persistence for short-lag origins.\n\nMechanism: When the gap between the last released observation and the target\nend date is <= 60 days, we use a spike-capped persistence forecast. The "}]
```

# Selected parent result

```json
{"mae": 531.9428571428572, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Spike-capped persistence for short-lag origins.

Mechanism: When the gap between the last released observation and the target
end date is <= 60 days, we use a spike-capped persistence forecast. The last
admissions value is capped at 2x the median of the last 4 weeks (or fewer if
history has fewer rows, minimum 2). This prevents single-week spikes from
inflating the forecast while leaving normal weeks unchanged.

When the gap > 60 days (stale origins), we use the multi-year same-week
seasonal median from the parent.

Fallbacks:
- If fewer than 2 rows available, use last_admissions directly.
- If last_admissions is missing or nonfinite, use med4.
- If history is empty, output 0.

No division is used. All date alignment is via calendar dates from task.json.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def stale_branch(history, target_end_date):
    """Parent's multi-year same-week seasonal median for stale targets."""
    first_history_date = history["date"].iloc[0].to_pydatetime()
    candidates = []

    k = 1
    while True:
        anchor = target_end_date - timedelta(days=364 * k)
        if anchor < first_history_date:
            break
        anchor_ts = pd.Timestamp(anchor)
        mask = (history["date"] - anchor_ts).abs().dt.days <= 7
        rows = history.loc[mask, "admissions"]
        candidates.extend(rows.tolist())
        k += 1

    if len(candidates) > 0:
        return float(np.median(candidates))

    # Fallback: parent's one-year nearest 14-day analogue
    analogue_date = target_end_date - timedelta(days=364)
    analogue_ts = pd.Timestamp(analogue_date)
    dist_days = (history["date"] - analogue_ts).abs().dt.days
    min_dist_idx = dist_days.idxmin()
    min_dist = int(dist_days.loc[min_dist_idx])

    if min_dist <= 14:
        return float(history.loc[min_dist_idx, "admissions"])
    else:
        # Fallback 1: ISO week match in the analogue's ISO year
        iso_year, iso_week, _ = analogue_date.isocalendar()
        iso_cal = history["date"].dt.isocalendar()
        mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
        candidates2 = history.loc[mask, "admissions"]

        if len(candidates2) > 0:
            return float(candidates2.median())
        else:
            # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
            year = analogue_date.year
            nov_start = pd.Timestamp(year=year, month=11, day=1)
            jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
            mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
            candidates3 = history.loc[mask2, "admissions"]

            if len(candidates3) > 0:
                return float(candidates3.median())
            else:
                # Fallback 3: overall median
                return float(history["admissions"].median())


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep rows on or before issue_date
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    latest_history_date = history["date"].iloc[-1].to_pydatetime()
    gap = (target_end_date - latest_history_date).days

    if gap <= 60:
        # Short-lag branch: spike-capped persistence
        last_admissions = history["admissions"].iloc[-1]

        # Get last 4 values (or fewer if history has fewer rows, minimum 2)
        n = min(4, len(history))
        n = max(n, 2)
        last_n = history["admissions"].iloc[-n:]
        med4 = float(np.median(last_n))

        if len(history) < 2:
            # Fewer than 2 rows: use last_admissions directly
            if (
                pd.notna(last_admissions)
                and np.isfinite(last_admissions)
                and last_admissions >= 0
            ):
                forecast = float(last_admissions)
            else:
                forecast = 0.0
        elif (
            pd.notna(last_admissions)
            and np.isfinite(last_admissions)
            and last_admissions >= 0
        ):
            if last_admissions > 2.0 * med4:
                forecast = 2.0 * med4
            else:
                forecast = float(last_admissions)
        else:
            # If last_admissions is missing or nonfinite, use med4
            forecast = med4
    else:
        # Stale branch: multi-year same-week seasonal median
        forecast = stale_branch(history, target_end_date)

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
