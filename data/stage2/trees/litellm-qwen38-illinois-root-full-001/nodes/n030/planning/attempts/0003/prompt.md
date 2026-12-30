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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 278.51646258503405, "summary": "Short-term momentum: during seasonal ramp or decline, admissions follow an approximately linear trajectory over 4-6 weeks. Primary signal is the slope of recent observations. Most reliable in short_ | Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Take the last min(6, available) observations from history.csv.\n  - Fit a linear trend y = a + b*x"}, {"node_id": "n006", "status": "PASS", "mae": 242.7112925170068, "summary": "The parent's linear trend extrapolation fails in long-lag regimes (predicts ~0 for November from a declining spring trend) and adds noise in short-lag. Same-week-last-year (SWLY) provides the correc | Same-Week-Last-Year (SWLY) with Lag-Adaptive Blending for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  1. Compute swly_date = target_end_date - 364 days (one year in weeks).\n  2. Fin"}, {"node_id": "n014", "status": "PASS", "mae": 233.8457142857143, "summary": "During seasonal acceleration (early flu ramp) or deceleration (post-peak decline), a 6-week linear fit averages over curvature and underestimates the current slope. A 4-week window captures the loca | Same-Week-Last-Year (SWLY) with Lag-Adaptive Blending for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  1. Compute swly_date = target_end_date - 364 days (one year in weeks).\n  2. Fin"}, {"node_id": "n030", "status": "PASS", "mae": 438.4956163930853, "summary": "The ratio of recent admissions to their same-week-last-year counterparts is a stable indicator of relative seasonal intensity. When the current season runs at X% of last year's pace, the target week | Seasonal Ratio (YoY Scale Factor) for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  1. Compute swly_target_date = target_end_date - 364 days. Find the row in history\n     closest to s"}]
```

# Selected parent result

```json
{"mae": 438.4956163930853, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal Ratio (YoY Scale Factor) for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_target_date = target_end_date - 364 days. Find the row in history
     closest to swly_target_date within ±7 days. If found, swly_target = its admissions.
  2. For each of the last min(4, n) observations, compute its swly_date = obs_date - 364 days.
     Find the closest row in history within ±7 days. If found and that row's admissions > 0,
     record ratio = obs_admissions / swly_admissions.
  3. If swly_target is not None and at least 2 valid ratios exist:
     scale = median(ratios); forecast = swly_target * scale.
  4. If swly_target is not None but fewer than 2 valid ratios:
     forecast = swly_target.
  5. If swly_target is None: fall back to 4-week linear trend extrapolation
     (fit y=a+bx on last min(4,n) points, extrapolate to target_end_date, clamp ≥0).
  6. Clamp final forecast to ≥ 0.

Applicability:
  - In short-lag regimes (recent observations available), the YoY ratio captures
    year-over-year intensity shifts directly. If the current season is running at
    63% of last year's pace, the target week should also be at ~63% of its SWLY.
  - In long-lag regimes (spring-to-winter gap), recent observations are in a different
    season, so their SWLY counterparts may not exist or may be in the same season
    (spring-to-spring), giving a stable ratio.
  - When fewer than 2 valid ratios exist (e.g., history too short for SWLY lookups),
    falls back to raw SWLY value.

Deviation from parent:
  - Replaces the additive 50/50 blend (0.5*SWLY + 0.5*trend) with a multiplicative
    seasonal ratio approach. The ratio method directly encodes the proportional
    relationship between current and prior year intensity, which is more natural
    for seasonal phenomena like influenza.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, target_date, tolerance_days=7):
    """Find the index in history_dates closest to target_date within tolerance."""
    diffs = (history_dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs.loc[idx] <= pd.Timedelta(days=tolerance_days):
        return idx
    return None


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    history_dates = history["date"]

    # Step 1: Find SWLY target value
    swly_target_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest(history_dates, swly_target_date)

    if swly_idx is not None:
        swly_target = float(history["admissions"].iloc[swly_idx])
    else:
        swly_target = None

    # Step 2: Compute ratios from recent observations
    n_recent = min(4, n)
    recent = history.iloc[-n_recent:]
    ratios = []

    for i in range(n_recent):
        obs_date = recent["date"].iloc[i]
        obs_admissions = float(recent["admissions"].iloc[i])
        obs_swly_date = obs_date - pd.Timedelta(days=364)
        obs_swly_idx = find_closest(history_dates, obs_swly_date)

        if obs_swly_idx is not None:
            swly_admissions = float(history["admissions"].iloc[obs_swly_idx])
            if swly_admissions > 0:
                ratios.append(obs_admissions / swly_admissions)

    # Step 3-5: Determine forecast
    if swly_target is not None:
        if len(ratios) >= 2:
            scale = float(np.median(ratios))
            forecast = swly_target * scale
        else:
            forecast = swly_target
    else:
        # Fallback: 4-week linear trend extrapolation
        if n < 3:
            forecast = float(history["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_recent, dtype=float)

            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx == 0:
                b = 0.0
                a = y_mean
            else:
                b = Sxy / Sxx
                a = y_mean - b * x_mean

            weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
            forecast = a + b * (n_recent - 1 + weeks_ahead)

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"message": "planner must return a directions object", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
