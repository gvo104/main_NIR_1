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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 416.54285714285714, "summary": "Primary signal: the most recent observed admissions. Expected effect: captures current level and short-term momentum. Plausible in short_lag (14-day gap) where the last observation is very recent; u | Naive Last Value with annual analogue fallback for weekly Florida influenza\nhospital admissions forecasting.\n\nMechanism:\n- If the gap between the last observation date and target_end_date is <= 60 d"}, {"node_id": "n006", "status": "PASS", "mae": 405.9428571428571, "summary": "For long-lag origins (gap > 60 days), blending the last observed value with the annual analogue at 50/50 weight should reduce MAE versus either signal alone, because the last value captures the curr | Blended long-lag: persistence + annual analogue for weekly Florida influenza\nhospital admissions forecasting.\n\nMechanism:\n- If the gap between the last observation date and target_end_date is <= 60 "}, {"node_id": "n014", "status": "PASS", "mae": 411.2142857142857, "summary": "For long-lag origins (gap > 60 days), the last observed value comes from a different seasonal phase (e.g., spring tail vs. winter peak) and carries little signal about the target week. Shifting the  | Annual-analogue-dominant long-lag blend for weekly Florida influenza\nhospital admissions forecasting.\n\nMechanism:\n- If the gap between the last observation date and target_end_date is <= 60 days,\n  "}, {"node_id": "n031", "status": "PASS", "mae": 411.05384615384617, "summary": "A single-point annual analogue is subject to week-to-week noise in flu admissions. Averaging all observations within a 12-week window centered on the analogue date captures the robust seasonal level | Peak-season window average analogue for weekly Florida influenza hospital\nadmissions forecasting.\n\nMechanism:\n- If the gap between the last observation date and target_end_date is <= 60 days,\n  use "}]
```

# Selected parent result

```json
{"mae": 411.05384615384617, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Peak-season window average analogue for weekly Florida influenza hospital
admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (persistence).
- If gap > 60 days (long-lag), compute analogue_center = target_end_date - 364 days.
  Select all history rows with dates in [analogue_center - 42 days, analogue_center + 42 days].
  If count >= 2, set analogue_value = mean of their admissions.
  If count < 2, fall back to the single closest observation to analogue_center (if within 14 days).
  If no observations within 14 days of analogue_center, use median of all history as ultimate fallback.
  Blend: prediction = 0.50 * last_value + 0.50 * analogue_value.
- Clamp to >= 0.

Rationale: A single-point annual analogue is subject to week-to-week noise in flu
admissions. Averaging all observations within a 12-week window centered on the
analogue date captures the robust seasonal level while smoothing stochastic
variation, reducing variance in the long-lag forecast.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history has fewer than 2 rows, use the single value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value
        prediction = last_value
    else:
        # Long lag: window average analogue
        analogue_center = target_end_date - pd.Timedelta(days=364)
        window_start = analogue_center - pd.Timedelta(days=42)
        window_end = analogue_center + pd.Timedelta(days=42)

        # Select rows within the 12-week window
        mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        window_rows = df[mask]

        if len(window_rows) >= 2:
            # Use mean of all observations in the window
            analogue_value = float(window_rows["admissions"].mean())
        elif len(window_rows) == 1:
            # Single observation in window: check if within 14 days of centre
            single_date = window_rows.iloc[0]["date"]
            diff_days = abs((single_date - analogue_center).days)
            if diff_days <= 14:
                analogue_value = float(window_rows.iloc[0]["admissions"])
            else:
                # Ultimate fallback: median of all history
                analogue_value = float(np.median(df["admissions"].values))
        else:
            # No observations in window: find closest to analogue_center
            date_diffs = (df["date"] - analogue_center).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs[idx].days
            if min_diff_days <= 14:
                analogue_value = float(df.iloc[idx]["admissions"])
            else:
                # Ultimate fallback: median of all history
                analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.50 * last_value + 0.50 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
