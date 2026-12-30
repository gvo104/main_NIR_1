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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 407.74285714285713, "summary": "Short-term persistence: the most recent admission count is the best single predictor for the next week. Most plausible in short-lag regime (14 days); degrades sharply for long lags where the last ob | Naive Last Observed Value forecast for weekly Florida influenza hospital admissions.\n\nMechanism: The forecast is the admissions value from the last row of history.csv,\nclipped to be nonnegative. Thi"}, {"node_id": "n007", "status": "PASS", "mae": 416.54285714285714, "summary": "The 28 validation origins have a 14-day lag, supporting persistence from the last observation; the 7 origins with 161-203-day lag violate that assumption and cause repeated stale forecasts. Switchin | Lag-regime hybrid forecast for weekly Florida influenza hospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days\n- If lag_days <= 28: use persistence (last o"}, {"node_id": "n016", "status": "PASS", "mae": 407.74285714285713, "summary": "At 14-day forecast origins, pure persistence captures the current level but discards seasonal acceleration visible in prior-year matching dates. Scaling the last observation by a damped 52-week rati | Damped seasonal-ratio persistence for short-lag origins with prior-year anchor for long lags.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days\n- If lag_days <= 28 (short-"}, {"node_id": "n034", "status": "PASS", "mae": 407.74285714285713, "summary": "At 14-day lead times, the prior-year target week gives the seasonal level while the current last observation gives the current season level. Scaling the prior-year target by a damped current/prior-y | Current-level scaled prior-year target for short-lag origins with prior-year anchor for long lags.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days\n- If lag_days <= 28 (s"}]
```

# Selected parent result

```json
{"mae": 407.74285714285713, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Current-level scaled prior-year target for short-lag origins with prior-year anchor for long lags.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28 (short-lag regime):
  - Find A_t: admissions at history date closest to (target_end_date - 364 days), within 7 days
  - Find A_l: admissions at history date closest to (last_date - 364 days), within 7 days
  - If both A_t and A_l are finite and > 0:
    - ratio = last_value / A_l, clamped to [0.5, 2.0]
    - prediction = A_t * (1 + 0.5 * (ratio - 1))
  - If A_l is missing or zero: use A_t if valid, else last_value
  - If A_t is missing or zero: use last_value
- If lag_days > 28 (long-lag regime):
  - Find nearest history date to (target_end_date - 365 days), within 28 days
  - If found: use that admissions value
  - Otherwise: prediction = last_value

Applicability: At 14-day lead times, the prior-year target week gives the seasonal level
while the current last observation gives the current season level. Scaling the prior-year
target by a damped current/prior-year last-week ratio makes the forecast depend on both
the specific target week's seasonal level and the current season's relative intensity.

Deviation from parent: The parent used last_value as the base scaled by A_t/A_l ratio.
This implementation uses A_t (prior-year target week) as the base, scaled by last_value/A_l
ratio. This better captures the seasonal level of the target week while adjusting for
current-season intensity relative to the prior-year same period.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value at the history date closest to target_date,
    accepting only dates within max_days. Returns None if no suitable date found."""
    if df.empty:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        val = df["admissions"].iloc[closest_idx]
        if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
            return float(val)
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Sort by date and retain only finite nonnegative admissions
        df = df.sort_values("date").reset_index(drop=True)
        df = df[
            df["admissions"].apply(
                lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            )
        ].reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # If target_end_date is not after last_date, just use last_value
            if target_end_date <= last_date:
                prediction = last_value
            else:
                lag_days = (target_end_date - last_date).days

                if lag_days <= 28:
                    # Short-lag regime: current-level scaled prior-year target
                    target_prior = target_end_date - timedelta(days=364)
                    last_prior = last_date - timedelta(days=364)

                    A_t = find_nearest_value(df, target_prior, max_days=7)
                    A_l = find_nearest_value(df, last_prior, max_days=7)

                    if A_t is None or A_t <= 0:
                        # A_t missing or zero: use last_value
                        prediction = last_value
                    elif A_l is None or A_l <= 0:
                        # A_l missing or zero: use A_t if valid, else last_value
                        prediction = A_t
                    else:
                        # Both valid: compute ratio and scale
                        ratio = last_value / A_l
                        # Clamp ratio to [0.5, 2.0]
                        ratio = max(0.5, min(2.0, ratio))
                        prediction = A_t * (1.0 + 0.5 * (ratio - 1.0))
                else:
                    # Long-lag regime: prior-year anchor
                    target_prior = target_end_date - timedelta(days=365)
                    date_diffs = (df["date"] - target_prior).abs()
                    min_diff = date_diffs.min()

                    if min_diff <= timedelta(days=28):
                        closest_idx = date_diffs.idxmin()
                        val = df["admissions"].iloc[closest_idx]
                        if (
                            isinstance(val, (int, float))
                            and math.isfinite(val)
                            and val >= 0
                        ):
                            prediction = float(val)
                        else:
                            prediction = last_value
                    else:
                        prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"ancestor_id": "n016", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
