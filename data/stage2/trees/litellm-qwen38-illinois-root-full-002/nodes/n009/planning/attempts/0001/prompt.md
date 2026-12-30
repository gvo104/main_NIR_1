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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 450.6, "summary": "A seasonal exponential smoothing model with 52-week period captures both the level and the annual shape, adapting to year-over-year amplitude changes. It uses all available history and naturally han | Holt-Winters Additive Seasonal (period=52) for weekly Illinois influenza hospital admissions.\n\nMechanism: Fits an additive Holt-Winters model with 52-week seasonality to capture\nboth the annual seas"}, {"node_id": "n009", "status": "PASS", "mae": 426.7871521069123, "summary": "A direct year-over-year analogue (value at the same calendar position 52 weeks prior) scaled by the ratio of recent activity to last year's activity at that position captures both seasonal position  | Seasonal Naive with Multiplicative Level Adjustment for weekly Illinois influenza\nhospital admissions.\n\nMechanism:\n  1. Compute the 52-week-prior analogue date (target_end_date - 364 days).\n  2. Fin"}]
```

# Selected parent result

```json
{"mae": 426.7871521069123, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal Naive with Multiplicative Level Adjustment for weekly Illinois influenza
hospital admissions.

Mechanism:
  1. Compute the 52-week-prior analogue date (target_end_date - 364 days).
  2. Find the observation closest to that date; call its value A.
  3. Compute recent_mean = mean of the last 4 observations.
  4. Compute base_mean = mean of up to 4 observations ending at the analogue date.
  5. ratio = recent_mean / base_mean (clipped to [0.1, 10] for robustness).
  6. prediction = A * ratio.

Rationale: Unlike Holt-Winters which fits a smooth seasonal curve from <3 cycles,
this uses the actual observed value at the matching calendar position, preserving
the true seasonal shape. The multiplicative ratio adjusts for year-over-year
intensity changes in recent activity.

Fallbacks:
  - If the 52-week analogue is not within ±7 days, fall back to the annual
    analogue (target_end_date - 365 days).
  - If fewer than 52 observations, use the annual analogue directly.
  - If base_mean is 0 or fewer than 2 base observations, set ratio = 1.0.
  - If prediction is non-finite or negative, clip to 0.

Deviation from plan: Added ratio clipping to [0.1, 10] as a robustness measure
against extreme ratios when base_mean is very small (e.g., off-season weeks with
near-zero admissions). This does not change the core mechanism.
"""

import json
import os
import numpy as np
import pandas as pd


def load_history(path):
    """Load history.csv and return a float Series indexed by date, sorted."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)
    return series


def find_closest(series, target_date):
    """Find the value and positional index in series closest to target_date."""
    if len(series) == 0:
        return None, -1
    idx = series.index.get_indexer([target_date], method="nearest")[0]
    if idx >= 0:
        return float(series.iloc[idx]), idx
    return None, -1


def annual_analogue(series, target_end_date):
    """Return the observation closest in date to (target_end_date - 365 days)."""
    analogue_date = target_end_date - pd.Timedelta(days=365)
    val, _ = find_closest(series, analogue_date)
    return val if val is not None else 0.0


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    if len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue directly
        prediction = annual_analogue(series, target_end_date)
    else:
        # Main mechanism: 52-week analogue with multiplicative level adjustment
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A, idx_a = find_closest(series, analogue_date)

        # Check if the closest observation is within ±7 days of analogue_date
        if idx_a >= 0 and abs((series.index[idx_a] - analogue_date).days) > 7:
            # Fall back to annual analogue (target - 365 days)
            analogue_date = target_end_date - pd.Timedelta(days=365)
            A, idx_a = find_closest(series, analogue_date)

        if A is None:
            prediction = 0.0
        else:
            # recent_mean = mean of the last 4 observations
            n_recent = min(4, len(series))
            recent_mean = float(series.iloc[-n_recent:].mean())

            # base_mean = mean of up to 4 observations ending at idx_a
            start_idx = max(0, idx_a - 3)
            base_values = series.iloc[start_idx : idx_a + 1]

            if len(base_values) < 2 or float(base_values.mean()) == 0.0:
                ratio = 1.0
            else:
                base_mean = float(base_values.mean())
                ratio = recent_mean / base_mean
                # Clip ratio for robustness against extreme values
                ratio = float(np.clip(ratio, 0.1, 10.0))

            prediction = A * ratio

    # Ensure nonnegative and finite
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
