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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 416.54285714285714, "summary": "Primary signal: the most recent observed admissions. Expected effect: captures current level and short-term momentum. Plausible in short_lag (14-day gap) where the last observation is very recent; u | Naive Last Value with annual analogue fallback for weekly Florida influenza\nhospital admissions forecasting.\n\nMechanism:\n- If the gap between the last observation date and target_end_date is <= 60 d"}, {"node_id": "n007", "status": "PASS", "mae": 370.82016812727045, "summary": "For short-lag origins (gap <= 60 days), scaling the last observed value by the ratio of last year's admissions at the target week to last year's admissions at the current week captures the expected  | Seasonal ratio adjustment for short-lag origins in weekly Florida influenza\nhospital admissions forecasting.\n\nMechanism:\n- If the gap between the last observation date and target_end_date is <= 60 d"}, {"node_id": "n017", "status": "PASS", "mae": 391.07654057004015, "summary": "Averaging the seasonal ratio (short-lag) or annual analogue value (long-lag) across all available years reduces variance in the estimate compared to using a single year. Expected benefit is most pro | Multi-year averaged seasonal ratio and annual analogue for weekly Florida\ninfluenza hospital admissions forecasting.\n\nMechanism:\n- If gap (last observation date to target_end_date) <= 60 days (short"}, {"node_id": "n037", "status": "PASS", "mae": 402.0051119986116, "summary": "For long-lag origins (gap > 60 days), the most recent year's value at the target week is the most relevant analogue. Earlier years may reflect different virus strains, immunity levels, or public hea | Single-year (k=1) annual analogue for long-lag, multi-year averaged seasonal ratio for short-lag.\n\nMechanism:\n- If gap (last observation date to target_end_date) <= 60 days (short-lag):\n  - For k=1,"}]
```

# Selected parent result

```json
{"mae": 402.0051119986116, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Single-year (k=1) annual analogue for long-lag, multi-year averaged seasonal ratio for short-lag.

Mechanism:
- If gap (last observation date to target_end_date) <= 60 days (short-lag):
  - For k=1,2,3: find row_a_k (closest observation to last_date - 364*k within
    14 days) and row_b_k (closest observation to target_end_date - 364*k within
    14 days).
  - If both found and row_a_k admissions > 0, record ratio_k = row_b_k / row_a_k.
  - Prediction = last_value * mean(ratios) if any ratios exist.
  - Fallback: last_value if no ratios found.

- If gap > 60 days (long-lag):
  - Compute analogue_target = target_end_date - 364 days (k=1 only).
  - Find the closest observation to analogue_target within 14 days.
  - If found: prediction = that observation's admissions value.
  - Else: prediction = median of all observations.
  - Clamp to max(0, prediction).

Rationale: For long-lag origins, the most recent year's value at the target week
is the most relevant analogue. Earlier years may reflect different virus strains,
immunity levels, or public health interventions, making them less predictive.
With limited history (e.g., 83 rows starting 2022-10-01), k=3 is unavailable
and k=2 may be from a very different season. Using only k=1 reduces variance
in the long-lag origin forecasts by removing unreliable earlier-year values.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, max_diff_days=14):
    """Find the row index in df whose date is closest to target_date within max_diff_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_diff_days:
        return idx
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short-lag: multi-year averaged seasonal ratio (unchanged from parent)
        ratios = []
        for k in range(1, 4):
            row_a_target = last_date - pd.Timedelta(days=364 * k)
            row_b_target = target_end_date - pd.Timedelta(days=364 * k)

            idx_a = find_closest(df, row_a_target, max_diff_days=14)
            idx_b = find_closest(df, row_b_target, max_diff_days=14)

            if idx_a is not None and idx_b is not None:
                row_a_value = float(df.iloc[idx_a]["admissions"])
                row_b_value = float(df.iloc[idx_b]["admissions"])
                if row_a_value > 0:
                    ratios.append(row_b_value / row_a_value)

        if ratios:
            prediction = last_value * float(np.mean(ratios))
        else:
            # Fallback: no valid ratios found
            prediction = last_value
    else:
        # Long-lag: single-year (k=1) annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        idx = find_closest(df, analogue_target, max_diff_days=14)
        if idx is not None:
            prediction = float(df.iloc[idx]["admissions"])
        else:
            # Fallback: median of all observations
            prediction = float(np.median(df["admissions"].values))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 370.82016812727045, "node_id": "n007"}, {"mae": 391.07654057004015, "node_id": "n017"}, {"mae": 402.0051119986116, "node_id": "n037"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
