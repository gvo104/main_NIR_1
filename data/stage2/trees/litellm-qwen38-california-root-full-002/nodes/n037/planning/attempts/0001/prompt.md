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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "The most recent observation is the best single predictor when the gap to target is small (14 days), as short-term level persistence dominates over seasonal change. Expected to be accurate for the 28 | Naive Last Observation with Long-Lag Fallback for weekly California influenza\nhospital admissions forecasting.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the most recent observation as the foreca"}, {"node_id": "n007", "status": "PASS", "mae": 516.0457142857142, "summary": "Averaging all history observations within ±14 days of the annual analogue date reduces sensitivity to single-week anomalies in the historical seasonal peak, producing a more stable long-lag forecast | Multi-week seasonal average for long-lag forecasting of weekly California\ninfluenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the most recent observation as the forecast.\n  "}, {"node_id": "n017", "status": "PASS", "mae": 522.3746031746032, "summary": "Widening the analogue window from ±14 to ±28 days around the annual analogue date captures more of the influenza seasonal peak, reducing sensitivity to the exact peak week and producing a more stabl | Long-lag ±28-day seasonal window for forecasting weekly California influenza\nhospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the most recent observation as the forecast.\n  Level p"}, {"node_id": "n037", "status": "PASS", "mae": 543.9550132440934, "summary": "At the 14-day short-lag horizon, the prior-year seasonal change from the week corresponding to the last observation to the week corresponding to target_end_date is a plausible signal; scaling the pr | Blended prior-year ratio for short-lag forecasting of weekly California\ninfluenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): Compute target_analogue = target_end_date - 364d\n  an"}]
```

# Selected parent result

```json
{"mae": 543.9550132440934, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Blended prior-year ratio for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Compute target_analogue = target_end_date - 364d
  and ref_analogue = last_date - 364d. For each analogue, find the history row
  with the smallest absolute date distance (tie: earliest date). Accept only if
  distance <= 7 days. If both analogues are accepted, ref_admissions >= 5, and
  0.25 <= last_admissions/ref_admissions <= 4.0, compute:
    seasonal = target_admissions * (last_admissions / ref_admissions)
    forecast = 0.5 * last_admissions + 0.5 * seasonal
  Otherwise, forecast = last_admissions.
- Long-lag (gap > 28 days): Mean of rows within ±28d of target_end_date - 364d;
  else median of last 4 observations; else last observation.
- Clip to nonnegative; if nonfinite, use last_admissions.

Deviation from parent: The parent used pure level persistence for short-lag
(gap <= 28). This version exploits the prior-year seasonal change between the
week corresponding to the last observation and the week corresponding to
target_end_date. When the target is in an active seasonal phase (e.g., influenza
ramp-up), the prior-year ratio provides a meaningful adjustment that the
persistence baseline discards. The 50/50 blend with persistence limits downside
when the current season differs from the prior year.

Control check trace:
- target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 <= 28
- target_analogue = 2024-11-23 - 364d = 2023-11-24
- ref_analogue = 2024-11-09 - 364d = 2023-11-09
- Closest to 2023-11-24: 2023-11-25 (dist=1d, admissions=459) → accepted
- Closest to 2023-11-09: 2023-11-11 (dist=2d, admissions=231) → accepted
- ref_admissions=231 >= 5, ratio=142/231≈0.615 ∈ [0.25, 4.0]
- seasonal = 459 * (142/231) ≈ 282.16
- forecast = 0.5*142 + 0.5*282.16 ≈ 212.08
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_row(df, target_date, max_dist_days=7):
    """Find the row in df closest to target_date. Tie: earliest date.
    Returns admissions (float) or None if no row within max_dist_days."""
    if len(df) == 0:
        return None
    dists = (df["date"] - target_date).abs()
    min_dist = dists.min()
    if min_dist > pd.Timedelta(days=max_dist_days):
        return None
    # Get all rows with minimum distance; df is sorted by date so first is earliest
    candidates = df[dists == min_dist]
    best = candidates.iloc[0]
    return float(best["admissions"])


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: blended prior-year ratio
        target_analogue = target_end_date - pd.Timedelta(days=364)
        ref_analogue = last_date - pd.Timedelta(days=364)

        target_admissions = find_closest_row(df, target_analogue, max_dist_days=7)
        ref_admissions = find_closest_row(df, ref_analogue, max_dist_days=7)

        if (
            target_admissions is not None
            and ref_admissions is not None
            and ref_admissions >= 5
            and 0.25 <= last_admissions / ref_admissions <= 4.0
        ):
            seasonal = target_admissions * (last_admissions / ref_admissions)
            forecast = 0.5 * last_admissions + 0.5 * seasonal
        else:
            forecast = last_admissions
    else:
        # Long-lag: annual analogue with ±28-day window
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=28)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.mean())
        else:
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 516.0457142857142, "node_id": "n007"}, {"mae": 522.3746031746032, "node_id": "n017"}, {"mae": 543.9550132440934, "node_id": "n037"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
