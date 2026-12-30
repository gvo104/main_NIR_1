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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 667.2857142857143, "summary": "Seasonal repetition: admissions at the same week last year approximate the target. Most plausible when seasonal pattern is stable year-over-year; works in both short and long lag regimes. | Annual Analogue forecast for weekly Florida influenza hospital admissions.\n\nMechanism: Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).\nSearch history for that exact "}, {"node_id": "n004", "status": "PASS", "mae": 416.54285714285714, "summary": "For the 28 short-lag origins (14-day gap), the last observation is 1 week before target and is a far better predictor than the same-week-last-year value. Switching to persistence for short lag while | Lag-adaptive persistence/analogue switch for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute gap_days = (target_end_date - last_observation_date).days.\n2. If gap_days <= 28 (sho"}, {"node_id": "n011", "status": "PASS", "mae": 419.0285714285714, "summary": "For long-lag origins where the last observation is 4-9 months stale (spring value predicting November), taking max(persistence, analogue) captures the seasonal peak when the annual analogue is highe | Max(persistence, analogue) for long-lag origins: weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Read task.json for target_end_date; read history.csv, sort by date.\n2. If history empty,"}, {"node_id": "n025", "status": "PASS", "mae": 466.11357142857145, "summary": "For short-lag origins (gap <= 28 days), blending the last two observations (70% most recent, 30% prior week) reduces the impact of single-week spikes or dips while preserving the strong persistence  | Two-week blend for short-lag origins: weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Read task.json for target_end_date; read history.csv, sort by date.\n2. If history empty, write 0.0 "}]
```

# Selected parent result

```json
{"mae": 466.11357142857145, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Two-week blend for short-lag origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28 and n >= 2: forecast = 0.7 * last_obs + 0.3 * second_last_obs.
5. If gap_days <= 28 and n == 1: forecast = last_obs.
6. If gap_days > 28: forecast = mean of last min(8, n) observations.
7. Clamp forecast to max(0.0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
For short-lag origins, the most recent observation carries a strong persistence signal,
but single-week spikes or dips can lead to over/under-estimation. Blending 70% of
the most recent week with 30% of the prior week provides a conservative hedge while
still being dominated by the latest observation. For long-lag origins, using the
mean of the last 8 observations smooths over recent volatility and provides a
reasonable central tendency estimate when the target is far in the future.

Deviation from parent: The parent used pure persistence for short-lag and
max(last_obs, annual_analogue) for long-lag. This implementation uses a 70/30
blend for short-lag and a trailing 8-week mean for long-lag, following the
selected planner direction n011-d001.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    n = len(df)
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        if n >= 2:
            second_last_obs = float(df.iloc[-2]["admissions"])
            forecast = 0.7 * last_obs + 0.3 * second_last_obs
        else:
            forecast = last_obs
    else:
        # Long lag: mean of last min(8, n) observations
        window = min(8, n)
        forecast = float(df["admissions"].iloc[-window:].mean())

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 416.54285714285714, "node_id": "n004"}, {"mae": 419.0285714285714, "node_id": "n011"}, {"mae": 466.11357142857145, "node_id": "n025"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
