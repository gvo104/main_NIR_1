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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 470.77142857142854, "summary": "Primary signal is annual seasonality. When target_end_date has a published value exactly 52 weeks earlier, that value estimates the target, especially in long_lag where current-season data are missi | 52-Week Calendar Analogue for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. Compute d0 = target_end_date - 364 days.\nIf a history row exists at ex"}, {"node_id": "n006", "status": "PASS", "mae": 335.8978118206787, "summary": "The ratio between the 52-week analogue and the value 2 weeks before it captures the expected seasonal slope. Multiplying the most recent observation by this ratio yields a forecast that reflects bot | Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal combines annual seasonality with current-season intensity.\n1. Compute d0 = target_end_date - 364"}, {"node_id": "n014", "status": "PASS", "mae": 343.0133117760015, "summary": "The ratio scaling multiplies the most recent observation by a seasonal slope, which is physically meaningful only when the recent observation is in the same season as the target. For long-lag origin | Seasonal Proximity Gating for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Compute d0 = target_end_date - 364 days (52-week analogue date).\n2. Compute the circular day-of-year distance"}, {"node_id": "n031", "status": "PASS", "mae": 361.9120130747028, "summary": "The ratio should represent last year's seasonal growth factor from the same calendar position as our last observation to last year's target date. For long-lag origins where the last observation is 4 | Aligned Seasonal Ratio for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Read task.json and history.csv.\n2. Compute d0 = target_end_date - 364 days. Find analogue = value at d0 (±14 day"}]
```

# Selected parent result

```json
{"mae": 361.9120130747028, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Aligned Seasonal Ratio for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute d0 = target_end_date - 364 days. Find analogue = value at d0 (±14 days).
3. Compute last_obs_date = date of the last row in history.
4. Compute aligned_ref_date = last_obs_date - 364 days.
5. Find aligned_ref = value at aligned_ref_date (±14 days) from history.
6. Get recent = last observation value.
7. If aligned_ref is not None and aligned_ref > 0 and analogue is not None:
   prediction = recent * (analogue / aligned_ref).
8. Fallback if aligned_ref is missing or zero:
   a. Use pre_analogue (target_end_date - 378 days, ±14 days) as denominator.
   b. If that is also missing or zero: use analogue directly.
   c. If analogue is also missing: mean of last 3 observations.
9. Clamp to nonnegative finite.

Applicability: Unlike the parent which gates on circular day-of-year distance
and falls back to the direct analogue for cross-season origins, this approach
always uses ratio scaling but aligns the denominator to the last observation's
calendar position. For long-lag origins where the last observation is 4-6 months
before the target, the aligned denominator captures the true seasonal trajectory
between the current position and the target, rather than an irrelevant mid-season
week-over-week change. For same-season origins where the last observation is close
to the target, the aligned_ref naturally approaches the analogue value, yielding
a ratio near 1 and a prediction close to the recent observation.

Material deviation: None. Implementation follows the planner instructions exactly.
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
        # Step 2: Compute d0 = target_end_date - 364 days (52-week analogue)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        analogue = find_value_at_date(df, d0, max_diff_days=14)

        # Step 3: Get last observation
        recent = float(df.iloc[-1]["admissions"])
        last_obs_date = df.iloc[-1]["date"].to_pydatetime()

        # Step 4: Compute aligned_ref_date = last_obs_date - 364 days
        aligned_ref_date = pd.Timestamp(last_obs_date - timedelta(days=364))
        aligned_ref = find_value_at_date(df, aligned_ref_date, max_diff_days=14)

        # Step 7: Main mechanism - aligned seasonal ratio
        if aligned_ref is not None and aligned_ref > 0 and analogue is not None:
            prediction = recent * (analogue / aligned_ref)
        else:
            # Step 8a: Fallback - use pre_analogue (target_end_date - 378 days)
            d1 = pd.Timestamp(target_end_date - timedelta(days=378))
            pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

            if pre_analogue is not None and pre_analogue > 0 and analogue is not None:
                prediction = recent * (analogue / pre_analogue)
            elif analogue is not None:
                # Step 8b: Use analogue directly
                prediction = analogue
            else:
                # Step 8c: Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Step 9: Clamp to nonnegative finite
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 335.8978118206787, "node_id": "n006"}, {"mae": 343.0133117760015, "node_id": "n014"}, {"mae": 361.9120130747028, "node_id": "n031"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
