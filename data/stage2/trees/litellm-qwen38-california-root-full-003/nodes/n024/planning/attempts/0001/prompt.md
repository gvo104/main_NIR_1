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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 896.8571428571429, "summary": "The admissions value 52 weeks before target_end_date is the best single predictor, as influenza seasonality is highly regular year-over-year. | Seasonal Naive: Same Week Last Year\n\nMechanism: Forecast for target_end_date equals the admissions value observed\n52 weeks (364 days) prior, found by calendar-date alignment in history.csv.\n\nApplica"}, {"node_id": "n004", "status": "PASS", "mae": 781.0071428571429, "summary": "For the 28 short-lag origins (lag ≤ 28 days), the current season's level (mean of last 4 observations) is a substantially better predictor than the 52-weeks-ago value. Switching to a recent average  | Short-lag recent average with seasonal fallback.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observation_date).days.\n- If target_lag_days <= 28 (short-lag): prediction = mean of "}, {"node_id": "n011", "status": "PASS", "mae": 781.0242857142857, "summary": "Averaging 2-3 observations within ±14 days of the 52-weeks-ago date produces a more stable seasonal predictor than a single point, reducing sensitivity to weekly noise around the flu peak. Expected  | Wider seasonal window for long-lag origins.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observation_date).days.\n- If target_lag_days <= 28 (short-lag): prediction = mean of the l"}, {"node_id": "n024", "status": "PASS", "mae": 516.0457142857142, "summary": "For 14-day lag origins, the last observed value is the best predictor because it is only 2 weeks from the target and captures the current level without dilution from older, less relevant observation | Short-lag persistence for weekly California influenza hospital admissions.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observation_date).days.\n- If target_lag_days <= 28 (short-l"}]
```

# Selected parent result

```json
{"mae": 516.0457142857142, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Short-lag persistence for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = the last observed admissions
  value. This is the persistence baseline, which captures the current level without
  dilution from older, less relevant observations.
- If target_lag_days > 28 (long-lag): compute anchor = target_end_date - 364 days.
  Select all rows where |date - anchor| <= 14 days.
  - If 1 or more rows selected: prediction = mean of their admissions.
  - If 0 rows: fall back to nearest single row to anchor.
  - If fewer than 53 total rows: use day-of-year matching with ±10 day tolerance.
  - Final fallback: overall mean of admissions.
- Fallback: if history is empty, prediction = 0.0.

Applicability: For short-lag origins (last observation within 28 days of target),
the most recent value is the best predictor because it is only 1-4 weeks from the
target and captures the current level. For long-lag origins where the last
observation is far from the target, averaging a window around the seasonal anchor
reduces variance from a single noisy week.

Deviation from parent (n011): The short-lag branch now uses the single last
observed value instead of the mean of the last 4 values. The rationale is that
during the rising phase of the flu season, averaging with older (lower) values
dilutes the signal. The persistence baseline (ancestor n000) achieved MAE 525.77
vs. 781.02 for the parent, with the gap attributed to this dilution effect on
the 28 short-lag origins that dominate the score.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag between last observation and target
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: wider seasonal window around 52-week-ago anchor
            anchor = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Select rows within ±14 days of anchor
                date_diff_days = (df["date"] - anchor).dt.days.abs()
                mask = date_diff_days <= 14
                selected = df[mask]

                if len(selected) >= 1:
                    prediction = float(selected["admissions"].mean())
                else:
                    # No rows within ±14 days: fall back to nearest single row
                    closest_idx = date_diff_days.idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback for short history: day-of-year matching with ±10 day tolerance
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 10
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
