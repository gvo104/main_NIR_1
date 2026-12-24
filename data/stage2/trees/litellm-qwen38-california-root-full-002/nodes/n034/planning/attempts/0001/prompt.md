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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "The most recent observation is the best single predictor when the gap to target is small (14 days), as short-term level persistence dominates over seasonal change. Expected to be accurate for the 28 | Naive Last Observation with Long-Lag Fallback for weekly California influenza\nhospital admissions forecasting.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the most recent observation as the foreca"}, {"node_id": "n007", "status": "PASS", "mae": 516.0457142857142, "summary": "Averaging all history observations within ±14 days of the annual analogue date reduces sensitivity to single-week anomalies in the historical seasonal peak, producing a more stable long-lag forecast | Multi-week seasonal average for long-lag forecasting of weekly California\ninfluenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the most recent observation as the forecast.\n  "}, {"node_id": "n016", "status": "PASS", "mae": 604.2742857142857, "summary": "Averaging the last two weekly observations for short-lag (14-day gap) forecasts reduces MAE by smoothing week-to-week stochastic noise while retaining responsiveness to level shifts. Expected to imp | Short-lag 2-week mean for weekly California influenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the mean of the last two weekly observations.\n  This smooths week-to-week sto"}, {"node_id": "n034", "status": "PASS", "mae": 516.0457142857142, "summary": "At the 14-day short-lag origins, the most recent released week better captures the current admissions level than an equal 2-week mean, especially during rapid seasonal rises. Reverting the short-lag | Last-observation short-lag forecast for weekly California influenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the single last observation (last_admissions).\n  This captures "}]
```

# Selected parent result

```json
{"mae": 516.0457142857142, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Last-observation short-lag forecast for weekly California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): use the single last observation (last_admissions).
  This captures the current admissions level directly, which is especially
  effective during rapid seasonal rises where the most recent week best
  represents the current state.
- Long-lag (gap > 28 days): compute analogue_date = target_end_date - 364 days.
  Select all history rows where abs(date - analogue_date) <= 14 days.
  If at least one such row exists, forecast = mean of their admissions.
  If no rows within ±14 days, fall back to median of last 4 observations,
  then single last observation.
- Clip to max(0, forecast). Ensure finite.

Applicability: Works across all 35 rolling origins. The short-lag origins
(~28 of them with 14-day gap) benefit from the last observation which
avoids the regression-to-mean introduced by averaging with a potentially
stale prior week. The 7 long-lag origins use the same multi-week seasonal
analogue as the parent.

Deviation from parent: The parent used the mean of the last two observations
for short-lag forecasts, which introduced a 2-week-mean regression that
hurt MAE (604.274 vs ancestor ~516). This version reverts to the single
last observation for short-lag, matching the ancestor approach.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Coerce admissions to float, drop nonfinite
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

    # Filter: keep rows with date <= issue_date when issue_date is present
    if "issue_date" in task:
        issue_date = pd.Timestamp(task["issue_date"])
        df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no valid rows remain, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df["date"].iloc[-1]
    last_admissions = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: use the last observation directly
        forecast = last_admissions
    else:
        # Long-lag: annual analogue with multi-week average
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±14 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.mean())
        else:
            # Fallback: median of last 4 observations
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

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

# Planning diagnostic
{"ancestor_id": "n007", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
