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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 6332.714285714285, "summary": "Most recent observation approximates the target when the horizon is short (14 days). During seasonal onset the series is rising, so this underestimates but provides a valid lower-bound anchor. For l | Naive last-observation model for weekly US influenza hospital admissions.\n\nMechanism: The forecast is simply the most recent observed admissions value\nfrom history.csv. During seasonal onset (short-"}, {"node_id": "n005", "status": "PASS", "mae": 6413.291428571429, "summary": "For the 28 origins whose target is 14 days after the latest observation, recent weekly increments contain onset momentum that the parent discards. A damped linear trend should forecast above the las | Short-lag damped trend with seasonal fallback for weekly US influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (0 < gap_days <= 21), compute a damped linear trend from\n  the last up "}, {"node_id": "n013", "status": "PASS", "mae": 6866.622857142857, "summary": "The parent applies the trend whenever the median of recent slopes is positive, which includes peak-season origins where values are high and roughly flat but the median slope is still slightly positi | Monotonicity-gated damped trend with naive fallback for weekly US influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (0 < gap_days <= 21), a monotonicity gate is applied first:\n  the"}, {"node_id": "n028", "status": "PASS", "mae": 4931.429381484751, "summary": "For 14-day origins, the prior-year target week scaled by the current/prior ratio at the last observed week carries seasonal level. Blending 50% with the last observation should reduce naive underpre | Bounded short-lag prior-year ratio blended with naive for weekly US influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (0 < gap_days <= 21): Compute a seasonal anchor at target-52 we"}]
```

# Selected parent result

```json
{"mae": 4931.429381484751, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Bounded short-lag prior-year ratio blended with naive for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21): Compute a seasonal anchor at target-52 weeks
  and a base at last_date-52 weeks using the prev() helper (exact, nearest within 7 days,
  median within ±4 weeks, or None). The ratio r = last_y / base is clipped to [0.5, 2.0].
  The seasonal prediction is anchor * r. The final prediction is a 50/50 blend of the
  last observed value (naive) and the seasonal prediction. This carries seasonal level
  information while limiting overshoot when the season is flat.
- For long-lag origins (gap > 21): Use the parent seasonal anchor (exact target-52 weeks,
  nearest 7 days, median 48-56 weeks, last_y, 0).
- If gap <= 0: prediction = last_y.
- If any component is missing or non-finite: fall back to last_y.

The prev(d) helper finds the observation at date d: exact match, nearest within 7 days,
median of dates within d±4 weeks, or None.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def prev_value(df, d):
    """Find the admissions value at date d using hierarchical fallback."""
    # Exact match
    exact = df[df["date"] == d]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - d).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of dates within d-4 weeks to d+4 weeks
    lower = d - timedelta(weeks=4)
    upper = d + timedelta(weeks=4)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor for long-lag: value near target - 52 weeks."""
    anchor_date = target - timedelta(weeks=52)

    # Exact match
    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target - 56 weeks and target - 48 weeks
    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    # Last value
    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        if gap_days <= 0:
            prediction = last_y
        elif gap_days <= 21:
            # Short-lag branch: prior-year ratio blended with naive
            anchor_date = target - timedelta(weeks=52)
            base_date = last_date - timedelta(weeks=52)

            anchor = prev_value(df, anchor_date)
            base = prev_value(df, base_date)

            if anchor is None or anchor <= 0 or base is None or base <= 0:
                prediction = last_y
            else:
                r = last_y / base
                if not np.isfinite(r) or r <= 0:
                    prediction = last_y
                else:
                    r = float(np.clip(r, 0.5, 2.0))
                    seasonal = anchor * r
                    prediction = 0.5 * last_y + 0.5 * seasonal
        else:
            # Long-lag branch: parent seasonal anchor
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, float(prediction))
        if not np.isfinite(prediction):
            prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
