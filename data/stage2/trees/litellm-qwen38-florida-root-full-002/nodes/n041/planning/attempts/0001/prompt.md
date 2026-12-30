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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 738.0714285714286, "summary": "Averaging the target week-of-month across all available years reduces year-to-year noise and gives a more robust seasonal estimate than a single-year analogue. Plausible in both lag regimes when 2+  | Seasonal Climatology (multi-year same-week average) for weekly Florida influenza\nhospital admissions.\n\nMechanism: Determine target month M and week-of-month W from target_end_date\n(W = ceil(day_of_m"}, {"node_id": "n008", "status": "PASS", "mae": 403.2857142857143, "summary": "When the last observation is within 28 days of target_end_date, the most recent value is the strongest predictor of the next week's admissions (the flu season is in a consistent phase). When the gap | Lag-aware hybrid: persistence for short gap, seasonal for long gap.\n\nMechanism:\n- Compute gap = (target_end_date - last_observation_date).days\n- If gap <= 28: use the last observation's admissions v"}, {"node_id": "n019", "status": "PASS", "mae": 416.54285714285714, "summary": "The multi-year month+week-of-month average dilutes the signal by mixing years with different flu intensity. Using only the single observation closest to target_end_date - 364 days captures the most  | Same-week-last-year for long lag (n008-d001).\n\nMechanism:\n- Compute gap = (target_end_date - last_observation_date).days\n- If gap <= 28: use the last observation's admissions value (persistence).\n- "}, {"node_id": "n041", "status": "PASS", "mae": 420.4357142857143, "summary": "Averaging all observations from the same calendar month in the most recent year captures that year's seasonal intensity using multiple data points (more robust than a single week) while remaining cu | Same-month-last-year average for long lag (n019-d001).\n\nMechanism:\n- Compute gap = (target_end_date - last_observation_date).days\n- If gap <= 28: use the last observation's admissions value (persist"}]
```

# Selected parent result

```json
{"mae": 420.4357142857143, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Same-month-last-year average for long lag (n019-d001).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation's admissions value (persistence).
- If gap > 28:
    M = target_end_date.month, Y = target_end_date.year - 1
    Filter history to rows where month == M and year == Y.
    If count > 0: prediction = mean of those admissions.
    This captures the most recent year's seasonal intensity using multiple
    data points (more robust than a single week) while remaining current
    (more responsive than multi-year averaging).
    Fallback: if no observations in that month/year, use multi-year
    month + week-of-month average. If still no match, use overall mean.
- If history is empty: prediction = 0.0.
- Ensure prediction is finite and nonnegative.

Deviation from parent: The parent selects the single closest observation to
(target_end_date - 364 days) within a ±21-day window. This implementation
averages ALL observations from the same calendar month in the previous year,
which is more robust to weekly noise and better captures the overall seasonal
level when flu intensity shifts between consecutive seasons.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Persistence: use last observation's admissions value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Seasonal branch: same-month-last-year average
        M = target_end_date.month
        Y = target_end_date.year - 1

        # Filter to rows where month == M and year == Y
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year

        same_month_last_year = df[(df["month"] == M) & (df["year"] == Y)]

        if len(same_month_last_year) > 0:
            # Average all observations from that month in the previous year
            prediction = float(same_month_last_year["admissions"].mean())
        else:
            # Fallback: multi-year month + week-of-month average
            W = week_of_month(target_end_date.day)
            df["dom"] = df["date"].dt.day
            df["wom"] = df["dom"].apply(week_of_month)

            matches = df[(df["month"] == M) & (df["wom"] == W)]

            if len(matches) > 0:
                prediction = float(matches["admissions"].mean())
            else:
                # Further fallback: overall mean of available history
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 403.2857142857143, "node_id": "n008"}, {"mae": 416.54285714285714, "node_id": "n019"}, {"mae": 420.4357142857143, "node_id": "n041"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
