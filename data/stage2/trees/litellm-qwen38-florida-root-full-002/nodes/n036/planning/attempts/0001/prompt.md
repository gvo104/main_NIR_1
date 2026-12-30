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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 407.74285714285713, "summary": "Short-term persistence: the most recent admission count is the best single predictor for the next week. Most plausible in short-lag regime (14 days); degrades sharply for long lags where the last ob | Naive Last Observed Value forecast for weekly Florida influenza hospital admissions.\n\nMechanism: The forecast is the admissions value from the last row of history.csv,\nclipped to be nonnegative. Thi"}, {"node_id": "n007", "status": "PASS", "mae": 416.54285714285714, "summary": "The 28 validation origins have a 14-day lag, supporting persistence from the last observation; the 7 origins with 161-203-day lag violate that assumption and cause repeated stale forecasts. Switchin | Lag-regime hybrid forecast for weekly Florida influenza hospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days\n- If lag_days <= 28: use persistence (last o"}, {"node_id": "n017", "status": "PASS", "mae": 404.75714285714287, "summary": "For the 7 origins with 161-203-day lags, the parent's raw prior-year same-week anchor is on average worse than persistence, but it may still carry seasonal direction. Replacing the raw anchor with a | Damped prior-year anchor for long-lag origins.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days\n- If lag_days <= 28: use persistence (last observed value)\n- If lag_days >"}, {"node_id": "n036", "status": "PASS", "mae": 393.7497206899337, "summary": "For short-lag origins, the prior-year week-over-week trajectory (rise or fall) provides a signal about the expected direction of change. A light blend (alpha=0.2) of the ratio-scaled prior-year targ | Seasonal ratio adjustment for short-lag origins with damped prior-year anchor for long-lag.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days\n- If lag_days > 28 (long-lag)"}]
```

# Selected parent result

```json
{"mae": 393.7497206899337, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Seasonal ratio adjustment for short-lag origins with damped prior-year anchor for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days > 28 (long-lag): find nearest history date to (target_end_date - 364 days);
  if within 14 days, use 0.75*last_value + 0.25*anchor; else persistence.
- If lag_days <= 28 (short-lag):
  a) Find nearest history date to (last_observed_date - 364 days) -> prior_last_val
  b) Find nearest history date to (target_end_date - 364 days) -> prior_target_val
  c) If both within 14 days and prior_last_val > 0:
     r = last_value / prior_last_val
     seasonal_forecast = r * prior_target_val
     prediction = 0.8 * last_value + 0.2 * seasonal_forecast
  d) Fallback to persistence (last_value) if conditions not met.

Applicability: For short-lag origins, the prior-year week-over-week trajectory
(rise or fall) provides directional signal. The ratio-scaled prior-year target
anticipates seasonal acceleration or deceleration that pure persistence misses.
For long-lag origins, the damped blend retains seasonal pull while limiting
anchor error.

Deviation: None from the selected direction.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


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

            lag_days = (target_end_date - last_date).days

            if lag_days > 28:
                # Long-lag regime: damped prior-year anchor
                target_prior = target_end_date - timedelta(days=364)

                date_diffs = (df["date"] - pd.Timestamp(target_prior)).abs()
                min_diff = date_diffs.min()

                if min_diff <= timedelta(days=14):
                    closest_idx = date_diffs.idxmin()
                    anchor = float(df["admissions"].iloc[closest_idx])
                    if math.isfinite(anchor):
                        prediction = 0.75 * last_value + 0.25 * anchor
                    else:
                        prediction = last_value
                else:
                    prediction = last_value
            else:
                # Short-lag regime: seasonal ratio adjustment
                # a) Find nearest history date to (last_observed_date - 364 days)
                prior_last_target = last_date - timedelta(days=364)
                prior_last_target_ts = pd.Timestamp(prior_last_target)
                date_diffs_last = (df["date"] - prior_last_target_ts).abs()
                min_diff_last = date_diffs_last.min()

                # b) Find nearest history date to (target_end_date - 364 days)
                prior_target_target = target_end_date - timedelta(days=364)
                prior_target_target_ts = pd.Timestamp(prior_target_target)
                date_diffs_target = (df["date"] - prior_target_target_ts).abs()
                min_diff_target = date_diffs_target.min()

                if min_diff_last <= timedelta(days=14) and min_diff_target <= timedelta(
                    days=14
                ):
                    closest_last_idx = date_diffs_last.idxmin()
                    prior_last_val = float(df["admissions"].iloc[closest_last_idx])

                    closest_target_idx = date_diffs_target.idxmin()
                    prior_target_val = float(df["admissions"].iloc[closest_target_idx])

                    if prior_last_val > 0:
                        r = last_value / prior_last_val
                        seasonal_forecast = r * prior_target_val
                        prediction = 0.8 * last_value + 0.2 * seasonal_forecast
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
