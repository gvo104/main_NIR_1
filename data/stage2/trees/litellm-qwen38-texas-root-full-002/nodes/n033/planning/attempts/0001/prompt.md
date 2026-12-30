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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 538.3956462585035, "summary": "In short_lag, admissions may have momentum; a least-squares trend over the last 6 weeks extrapolated to target_end captures acceleration or decay. | Recent 6-week linear trend forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Fit a least-squares linear trend (y = a + b*t) to the last 6 weekly\nobservations, then extrapolate to "}, {"node_id": "n006", "status": "PASS", "mae": 470.77142857142854, "summary": "For short-lag origins (target 14 days ahead), the prior-year same-week value captures the seasonal level more reliably than a 6-week linear trend extrapolation. Influenza peaks are driven by recurri | Seasonal naive forecast (prior-year same-week) for weekly Texas influenza hospital admissions.\n\nMechanism: Compute the prior-year target date (target_end_date - 365 days).\nFind the observation in hi"}, {"node_id": "n015", "status": "PASS", "mae": 429.35714285714283, "summary": "Using the median of all observations within ±14 days of the prior-year target date is more robust to single-week anomalies (spikes or reporting gaps) than the parent's single closest point. This red | Neighborhood seasonal reference forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Compute the prior-year target date (target_end_date - 365 days).\nFind all observations whose date"}, {"node_id": "n033", "status": "PASS", "mae": 360.2585714285715, "summary": "For origins where the last observation is within 28 days of the target (short-lag), blending the seasonal reference with the median of the last 3 observations captures the current epidemic level, wh | Seasonal reference blended with recent level for short-lag origins.\n\nMechanism:\n1. Compute the prior-year target date (target_end_date - 365 days).\n2. Find all observations whose date falls within ±"}]
```

# Selected parent result

```json
{"mae": 360.2585714285715, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal reference blended with recent level for short-lag origins.

Mechanism:
1. Compute the prior-year target date (target_end_date - 365 days).
2. Find all observations whose date falls within ±14 days of this prior-year target.
   The seasonal reference is the median of those observations' admissions values.
   Fallback: if no observations fall within ±14 days, use the median of the last min(12, n) observations.
3. Determine if this is a short-lag origin: check if (target_end_date - last_observation_date).days <= 28.
4. If short-lag: compute recent_median = median of the last 3 observations (or all available if fewer than 3).
   Compute blend = 0.7 * seasonal_reference + 0.3 * recent_median.
5. If long-lag (gap > 28 days): use seasonal_reference alone.
6. Ensure output is finite and nonnegative.

Rationale: For origins where the last observation is within 28 days of the target,
the recent observations reflect the current epidemic level, which may differ from
the prior-year level due to inter-annual variation in epidemic intensity. A weighted
blend hedges between the two signals, expected to lower MAE on short-lag origins
where the current level deviates from the prior-year reference.

Deviation from parent: Adds a blending step for short-lag origins that incorporates
the recent epidemic level (median of last 3 observations) with a 0.3 weight,
reducing over-reliance on the prior-year seasonal reference when current conditions
differ.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Step 1-2: Compute seasonal reference
        prior_year_target = target_end_date - pd.Timedelta(days=365)
        date_diffs = (df["date"] - prior_year_target).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        W = df[mask]

        if len(W) >= 1:
            seasonal_reference = float(W["admissions"].median())
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            seasonal_reference = float(df["admissions"].iloc[-k:].median())

        # Step 3: Determine if short-lag
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        # Step 4-5: Blend or use seasonal reference alone
        if gap_days <= 28:
            # Short-lag: blend with recent level
            k_recent = min(3, n)
            recent_median = float(df["admissions"].iloc[-k_recent:].median())
            prediction = 0.7 * seasonal_reference + 0.3 * recent_median
        else:
            # Long-lag: use seasonal reference alone
            prediction = seasonal_reference

    # Step 6: Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
