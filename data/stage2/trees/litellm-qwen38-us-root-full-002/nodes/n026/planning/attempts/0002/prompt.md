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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 6332.714285714285, "summary": "Most recent observation approximates the target when the horizon is short (14 days). During seasonal onset the series is rising, so this underestimates but provides a valid lower-bound anchor. For l | Naive last-observation model for weekly US influenza hospital admissions.\n\nMechanism: The forecast is simply the most recent observed admissions value\nfrom history.csv. During seasonal onset (short-"}, {"node_id": "n005", "status": "PASS", "mae": 6413.291428571429, "summary": "For the 28 origins whose target is 14 days after the latest observation, recent weekly increments contain onset momentum that the parent discards. A damped linear trend should forecast above the las | Short-lag damped trend with seasonal fallback for weekly US influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (0 < gap_days <= 21), compute a damped linear trend from\n  the last up "}, {"node_id": "n012", "status": "PASS", "mae": 5902.0, "summary": "The parent's 0.8 damping factor overpredicts during onset and peak by roughly 37.5% relative to the optimal trend contribution. Reducing to 0.5 should lower MAE on the 28 short-lag origins where the | Short-lag damped trend with seasonal fallback for weekly US influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (0 < gap_days <= 21), compute a damped linear trend from\n  the last up "}, {"node_id": "n026", "status": "PASS", "mae": 4946.142151755334, "summary": "During onset the flu curve accelerates non-linearly, so a damped linear trend underpredicts the 2-week-ahead value. Replacing the local slope with last year's seasonal shape ratio (target_week_ly /  | Seasonal shape ratio for short-lag origins, with damped trend and seasonal anchor fallbacks.\n\nMechanism:\n- For short-lag origins (0 < gap_days <= 21), use last year's seasonal shape ratio:\n  ratio ="}]
```

# Selected parent result

```json
{"mae": 4946.142151755334, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal shape ratio for short-lag origins, with damped trend and seasonal anchor fallbacks.

Mechanism:
- For short-lag origins (0 < gap_days <= 21), use last year's seasonal shape ratio:
  ratio = admissions(ly_target_date) / admissions(ly_current_date), where
  ly_current_date = last_observed_date - 52 weeks and ly_target_date = target_end_date - 52 weeks.
  The forecast is last_y * ratio. This captures non-linear acceleration during flu onset
  that a linear trend cannot.
- If the seasonal shape ratio cannot be computed (missing last-year observations, zero
  denominator, or non-finite ratio), fall back to the parent's damped linear trend
  (median slope of last up to 4 rows, 0.5 damping factor).
- If the damped trend also fails (fewer than 3 recent rows or no positive slope),
  fall back to the seasonal anchor (target - 52 weeks, nearest within 7 days, or
  median of 48-56 week window, or last_y, or 0).
- For long-lag origins (gap_days > 21), use the seasonal anchor directly.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.

Deviation from parent: Replaced the damped linear trend as the primary short-lag
mechanism with the seasonal shape ratio, which better captures non-linear growth
during active flu season onset.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value for the row nearest to target_date within max_days."""
    if df.empty:
        return None
    diff = (df["date"] - target_date).dt.days.abs()
    near_mask = diff <= max_days
    if not near_mask.any():
        return None
    nearest_idx = diff[near_mask].idxmin()
    return float(df.loc[nearest_idx, "admissions"])


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor: value near target - 52 weeks."""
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


def compute_damped_trend(df, last_date, last_y, gap_days):
    """Compute damped linear trend from last up to 4 recent rows. Returns None if preconditions fail."""
    cutoff = last_date - timedelta(days=35)
    recent = df[df["date"] >= cutoff]

    if len(recent) < 3:
        return None

    recent_tail = recent.tail(4).reset_index(drop=True)

    slopes = []
    for i in range(1, len(recent_tail)):
        delta_days = (recent_tail.loc[i, "date"] - recent_tail.loc[i - 1, "date"]).days
        if delta_days > 0:
            y_curr = float(recent_tail.loc[i, "admissions"])
            y_prev = float(recent_tail.loc[i - 1, "admissions"])
            slope_i = (y_curr - y_prev) / (delta_days / 7.0)
            slopes.append(slope_i)

    if not slopes:
        return None

    s = float(np.median(slopes))
    if not np.isfinite(s) or s <= 0:
        return None

    p = last_y + 0.5 * s * (gap_days / 7.0)
    if not np.isfinite(p) or p < 0:
        return None

    return p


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

        prediction = None

        # Short-lag branch: try seasonal shape ratio first, then damped trend
        if 0 < gap_days <= 21:
            # Seasonal shape ratio
            ly_current_date = last_date - timedelta(weeks=52)
            ly_target_date = target - timedelta(weeks=52)

            ly_current_val = find_nearest_value(df, ly_current_date, max_days=7)
            ly_target_val = find_nearest_value(df, ly_target_date, max_days=7)

            if (
                ly_current_val is not None
                and ly_target_val is not None
                and ly_current_val > 0
            ):
                ratio = ly_target_val / ly_current_val
                if np.isfinite(ratio) and ratio >= 0:
                    p = last_y * ratio
                    if np.isfinite(p) and p >= 0:
                        prediction = p

            # Fallback: damped trend
            if prediction is None:
                prediction = compute_damped_trend(df, last_date, last_y, gap_days)

        # Long-lag or all fallbacks failed: seasonal anchor
        if prediction is None:
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
