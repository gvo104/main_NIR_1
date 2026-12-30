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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 667.2857142857143, "summary": "Primary signal: admissions at the same calendar period one year prior. Expected effect: captures the seasonal peak/trough pattern. Plausible in both lag regimes, especially long_lag where recent dat | Annual Analogue forecast for weekly Florida influenza hospital admissions.\n\nMechanism: The primary signal is the admissions value at the same calendar\nperiod one year prior (target_end_date - 364 da"}, {"node_id": "n004", "status": "PASS", "mae": 416.54285714285714, "summary": "On short-lag origins (target_lag_days ≤ 14), the most recent observation is a stronger 1-week-ahead predictor than the annual analogue because flu admissions have strong week-to-week autocorrelation | Lag-adaptive persistence/analogue switch for weekly Florida influenza hospital admissions.\n\nMechanism:\n- Short-lag (target_lag_days <= 14): The most recent observation is used as the\n  forecast (per"}, {"node_id": "n010", "status": "PASS", "mae": 404.93142857142857, "summary": "The annual analogue over-predicts on long-lag origins relative to pure persistence (parent MAE 416.54 > persistence baseline 407.74, difference attributable to 7 long-lag origins). A convex blend of | Damped seasonal blend for long-lag origins in weekly Florida influenza hospital admissions.\n\nMechanism:\n- Short-lag (target_lag_days <= 14): Pure persistence (last observation), unchanged from paren"}, {"node_id": "n023", "status": "PASS", "mae": 405.23428571428576, "summary": "The fixed 0.6/0.4 blend over-weights the annual analogue when recent and analogue values disagree substantially (different seasonal regimes). Adapting the analogue weight downward when disagreement  | Adaptive long-lag blend weight based on recent-analogue agreement for weekly Florida\ninfluenza hospital admissions.\n\nMechanism:\n- Short-lag (target_lag_days <= 14): Pure persistence (last observatio"}]
```

# Selected parent result

```json
{"mae": 405.23428571428576, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Adaptive long-lag blend weight based on recent-analogue agreement for weekly Florida
influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence (last observation), unchanged from parent.
- Long-lag (target_lag_days > 14): Convex blend of the recent level (last observation)
  and the annual analogue (closest observation to target_end_date - 364 days), with
  adaptive analogue weight:
    * If relative_diff < 0.3 (agreement): weight_analogue = 0.5
    * If relative_diff >= 0.3 (disagreement): weight_analogue = 0.2
  where relative_diff = |recent_level - analogue_value| / max(recent_level, analogue_value, 1)

This reduces over-prediction on long-lag origins where the analogue is from a peak-season
week but the recent level is from a trough (or vice versa).

Fallbacks:
- If n_rows < 53 or the closest analogue observation is more than 21 days from the
  target analogue date, fall back to persistence (last observation).
- If prediction is not finite or negative, use the median of all observations.

Deviation from parent: The parent used a fixed 0.6/0.4 blend. This version adapts the
analogue weight downward (from 0.4 to 0.2) when recent and analogue values disagree
substantially, and slightly upward (from 0.4 to 0.5) when they agree, to better
handle different seasonal regimes.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 14:
        # Short-lag: use most recent observation (persistence)
        prediction = last_obs_value
    else:
        # Long-lag: adaptive seasonal blend
        if n_rows < 53:
            # Fallback: insufficient history for reliable analogue
            prediction = last_obs_value
        else:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            min_diff_days = int(date_diffs.iloc[min_diff_idx].days)

            if min_diff_days > 21:
                # Fallback: no close analogue match
                prediction = last_obs_value
            else:
                analogue_value = float(df.loc[min_diff_idx, "admissions"])
                recent_level = last_obs_value

                # Compute relative difference
                denom = max(recent_level, analogue_value, 1.0)
                relative_diff = abs(recent_level - analogue_value) / denom

                # Adaptive weight
                if relative_diff < 0.3:
                    weight_analogue = 0.5
                else:
                    weight_analogue = 0.2

                prediction = (
                    1.0 - weight_analogue
                ) * recent_level + weight_analogue * analogue_value

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
