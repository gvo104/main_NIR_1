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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 532.7142857142857, "summary": "Flu admissions are strongly seasonal with a ~52-week cycle. The value from the same calendar period in the prior year is a robust baseline for the target week, regardless of the observation lag. Thi | Seasonal naive forecast: annual analogue at same calendar week.\n\nMechanism: The value from the same calendar period in the prior year\n(target_end_date - 364 days, i.e., exactly 52 weeks) is used as "}, {"node_id": "n006", "status": "PASS", "mae": 349.74285714285713, "summary": "For 14-day lags (28/35 origins), the most recent observation is a stronger predictor than the prior-year analogue because flu admissions evolve gradually week-to-week during an active season. For lo | Lag-adaptive forecast: persistence for short lags, seasonal naive for long lags.\n\nMechanism:\n  1. Compute lag = (target_end_date - last_observation_date).days.\n  2. If lag <= 21: use the last observ"}, {"node_id": "n015", "status": "PASS", "mae": 362.80413707857065, "summary": "Parent uses a prior-year same-week analogue for lags > 21 days, which is appropriate for the seven long-lag origins, but it discards current-season intensity visible in the latest stale observation. | Long-lag damped current-to-prior-year ratio correction.\n\nMechanism:\n  1. Read task.json and history.csv; filter to date <= issue_date.\n  2. Compute lag = (target_end_date - last_observation_date).da"}]
```

# Selected parent result

```json
{"mae": 362.80413707857065, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Long-lag damped current-to-prior-year ratio correction.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21: use the last observed admissions value (persistence).
  4. If lag > 21:
     a. Find p_target: the observation closest to (target_end_date - 364 days)
        within a 7-day window.
     b. If p_target is not found, fall back to median of all admissions (or 0).
     c. Otherwise, find p_last: the observation closest to (last_date - 364 days)
        within a 7-day window.
     d. If last > 0 and p_last > 0 and p_last is found:
        - factor = sqrt(last / p_last)
        - factor = clip(factor, 0.25, 4.0)
        - prediction = p_target * factor
     e. Else: prediction = p_target
  5. Clamp to nonnegative; replace nonfinite with 0.

Rationale:
  When the last observation is stale (lag > 21 days), the parent's seasonal
  naive (prior-year same-week) ignores the current-season intensity visible
  in the latest observation. If the latest observation is systematically above
  or below its prior-year same week, a damped ratio correction (square-root
  of the ratio, clipped) to the prior-year target should improve forecasts.
  The square-root damping and clipping limit damage from the 161-203 day gap
  and noisy ratios.

Control trace:
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 > 21.
  p_target: closest to 2023-11-18 -> found at 2023-11-18 with value 123.
  p_last: closest to 2023-04-29 -> found at 2023-04-29 with value 37.
  factor = sqrt(163/37) ≈ 2.099, clipped to [0.25, 4.0] -> 2.099.
  prediction = 123 * 2.099 ≈ 258.2.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, history_values, target_date, max_days=7):
    """Find the value in history closest to target_date within max_days.

    Returns (found: bool, value: float).
    """
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return False, None
    idx = diffs[mask].idxmin()
    return True, float(history_values.loc[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter to observations published by issue_date
    history = history[history["date"] <= issue_date].copy()

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        last = float(history.loc[history["date"].idxmax(), "admissions"])
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Persistence branch
            prediction = last
        else:
            # Long-lag branch with damped ratio correction
            # Find prior-year target analogue
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date
            )

            if not found_target:
                # Fallback: median of all observations
                prediction = float(history["admissions"].median())
            else:
                # Find prior-year last-observation analogue
                p_last_date = last_date - pd.Timedelta(days=364)
                found_last, p_last = find_closest(
                    history["date"], history["admissions"], p_last_date
                )

                if found_last and last > 0 and p_last > 0:
                    factor = np.sqrt(last / p_last)
                    factor = min(4.0, max(0.25, factor))
                    prediction = p_target * factor
                else:
                    prediction = p_target

    # Clamp to nonnegative and ensure finite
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
