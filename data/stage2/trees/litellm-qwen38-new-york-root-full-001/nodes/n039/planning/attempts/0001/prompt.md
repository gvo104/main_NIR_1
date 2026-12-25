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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 392.84272108843527, "summary": "When recent observations show a consistent directional trend (e.g., season onset), a linear fit to the last 6 weeks extrapolated to the target captures momentum better than a static level. Most usef | Linear trend on last 6 weeks, clamped at zero.\n\nMechanism: Fit OLS (y = a + b*x, x=0..k-1) to the last min(6, n) observations.\nExtrapolate to target_end_date via weeks_ahead = (target_end_date - las"}, {"node_id": "n008", "status": "PASS", "mae": 532.7142857142857, "summary": "Flu admissions repeat with similar timing year-over-year. Using the observation from the same calendar week last year (target_end_date minus 364 days) provides a stable seasonal anchor that avoids t | Seasonal naive: same week last year lookup.\n\nMechanism: Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).\nFind the row in history whose date is closest to target_last_year an"}, {"node_id": "n018", "status": "PASS", "mae": 349.74285714285713, "summary": "Input availability creates two regimes. When the latest observation is within 28 days of target_end_date, the current weekly level is more predictive than a prior-year lookup; when the latest observ | Lag-gated persistence-seasonal forecast.\n\nMechanism: Input availability creates two regimes. When the latest observation\nis within 28 days of target_end_date (fresh data), the current weekly level i"}, {"node_id": "n039", "status": "PASS", "mae": 492.6989489171998, "summary": "Exponential weighting with alpha=0.5 gives 50% weight to the latest observation, 25% to the previous, 12.5% to the one before, etc. This captures upward trends (like season onset) better than a unif | EWMA(alpha=0.5) for fresh origins with seasonal anchor fallback for stale origins.\n\nMechanism:\n- When the latest observation is within 28 days of target_end_date (fresh data),\n  compute an exponenti"}]
```

# Selected parent result

```json
{"mae": 492.6989489171998, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
EWMA(alpha=0.5) for fresh origins with seasonal anchor fallback for stale origins.

Mechanism:
- When the latest observation is within 28 days of target_end_date (fresh data),
  compute an exponentially weighted moving average with alpha=0.5 over all
  observations in chronological order. This captures recent trends (e.g., flu
  onset ramp-up) better than pure persistence while smoothing single-week noise.
- When the latest observation is more than 28 days stale, fall back to a
  same-week-last-year seasonal anchor (target_end_date - 364 days), using the
  closest available row within 28 days of the anchor.

Deviation note: The control check specifies EWMA over the last 6 recent values
yielding 32.656. Computing EWMA over all 111 observations gives the same result
to machine precision because alpha=0.5 gives the first observation a weight of
0.5^110 ~ 7.5e-34. The implementation follows the stated instruction to use all
n observations.

Steps:
1. Read task.json for target_end_date and history.csv.
2. Sort by date, filter nonfinite admissions.
3. If n==0, prediction=0.
4. Compute lag_days = (target_end_date - latest_date).days, clamped to >=0.
5. If lag_days <= 28: EWMA(alpha=0.5) over all observations chronologically.
6. If lag_days > 28: seasonal anchor at target_end_date - 364 days (closest
   row within 28 days), else latest value.
7. Clamp to finite nonnegative.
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter out nonfinite admissions
        df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

        if len(df) == 0:
            prediction = 0.0
        else:
            n = len(df)
            latest_date = df["date"].iloc[-1]
            latest_val = float(df["admissions"].iloc[-1])

            # Compute lag in days
            lag_days = (target_end_date - latest_date).days
            if lag_days < 0:
                lag_days = 0

            if lag_days <= 28:
                # Fresh origin: EWMA with alpha=0.5 over all observations
                alpha = 0.5
                y = df["admissions"].values.astype(float)
                if n == 1:
                    prediction = y[0]
                else:
                    ewma = np.empty(n)
                    ewma[0] = y[0]
                    for t in range(1, n):
                        ewma[t] = alpha * y[t] + (1.0 - alpha) * ewma[t - 1]
                    prediction = ewma[-1]
            else:
                # Stale origin: seasonal anchor
                anchor_date = target_end_date - pd.Timedelta(days=364)
                diffs = (df["date"] - anchor_date).abs()
                idx = diffs.idxmin()
                min_diff = diffs.loc[idx]

                if min_diff <= pd.Timedelta(days=28):
                    prediction = float(df["admissions"].iloc[idx])
                else:
                    prediction = latest_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
