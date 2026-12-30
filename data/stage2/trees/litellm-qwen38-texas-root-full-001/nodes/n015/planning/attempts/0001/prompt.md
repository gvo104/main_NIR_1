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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 470.77142857142854, "summary": "Primary signal is annual seasonality. When target_end_date has a published value exactly 52 weeks earlier, that value estimates the target, especially in long_lag where current-season data are missi | 52-Week Calendar Analogue for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. Compute d0 = target_end_date - 364 days.\nIf a history row exists at ex"}, {"node_id": "n006", "status": "PASS", "mae": 335.8978118206787, "summary": "The ratio between the 52-week analogue and the value 2 weeks before it captures the expected seasonal slope. Multiplying the most recent observation by this ratio yields a forecast that reflects bot | Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal combines annual seasonality with current-season intensity.\n1. Compute d0 = target_end_date - 364"}, {"node_id": "n015", "status": "PASS", "mae": 436.2802632783868, "summary": "The parent uses a single (analogue, pre_analogue) pair and a single recent observation, making the forecast sensitive to anomalous values in any one week. Computing the seasonal ratio at multiple of | Multi-point seasonal ratio with smoothed recent level for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Compute d0 = target_end_date - 364 days (52-week analogue date).\n2. Compute multi"}]
```

# Selected parent result

```json
{"mae": 436.2802632783868, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Multi-point seasonal ratio with smoothed recent level for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Compute multi-point seasonal ratios: for k in [1, 3, 5], compute
   ratio_k = value(d0) / value(d0 - 14*k days) using find_value_at_date with max_diff_days=14.
   Discard any ratio where the denominator is 0 or missing. Average the remaining valid ratios.
3. Compute smoothed recent: take the last 4 observations (or fewer if history is short),
   apply exponential weights [0.4, 0.3, 0.2, 0.1] (normalized to sum to 1, adjusted if fewer
   than 4 points). The most recent observation receives the highest weight.
4. Prediction = smoothed_recent * average_ratio.
5. Fallback: if average_ratio is unavailable (all denominators zero or missing), use the
   direct analogue value at d0. If analogue is also missing, use mean of last 3 observations.
6. Clamp to nonnegative finite.

Applicability: Best when the current season is tracking at a different intensity than the
previous year. Averaging multiple seasonal slope estimates at different offsets (1-week,
3-week, 5-week) reduces variance from single-week noise while preserving the core mechanism
of scaling current intensity by expected seasonal slope. The smoothed recent base further
reduces sensitivity to anomalous values in any single week.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        # Compute multi-point ratios: ratio_k = value(d0) / value(d0 - 14*k days)
        ratios = []
        for k in [1, 3, 5]:
            d_offset = pd.Timestamp(target_end_date - timedelta(days=364 + 14 * k))
            val_d0 = find_value_at_date(df, d0, max_diff_days=14)
            val_d_offset = find_value_at_date(df, d_offset, max_diff_days=14)

            if val_d0 is not None and val_d_offset is not None and val_d_offset > 0:
                ratios.append(val_d0 / val_d_offset)

        # Compute smoothed recent: last 4 observations with exponential weights
        n_recent = min(4, len(df))
        recent_values = df["admissions"].tail(n_recent).values.tolist()

        if n_recent == 4:
            weights = [0.4, 0.3, 0.2, 0.1]
        elif n_recent == 3:
            weights = [0.4, 0.3, 0.2]
        elif n_recent == 2:
            weights = [0.4, 0.3]
        else:
            weights = [0.4]

        # Normalize weights to sum to 1
        w_sum = sum(weights)
        weights = [w / w_sum for w in weights]

        # Apply weights: most recent gets highest weight (0.4)
        # recent_values is ordered oldest to newest, so reverse it
        smoothed_recent = sum(w * v for w, v in zip(weights, reversed(recent_values)))

        # Primary mechanism: smoothed recent scaled by average seasonal ratio
        if ratios:
            average_ratio = sum(ratios) / len(ratios)
            prediction = smoothed_recent * average_ratio
        else:
            # Fallback: use direct analogue
            analogue = find_value_at_date(df, d0, max_diff_days=14)
            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
