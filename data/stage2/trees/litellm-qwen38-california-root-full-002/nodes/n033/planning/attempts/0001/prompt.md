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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "The most recent observation is the best single predictor when the gap to target is small (14 days), as short-term level persistence dominates over seasonal change. Expected to be accurate for the 28 | Naive Last Observation with Long-Lag Fallback for weekly California influenza\nhospital admissions forecasting.\n\nMechanism:\n- Short-lag (gap <= 28 days): use the most recent observation as the foreca"}, {"node_id": "n006", "status": "PASS", "mae": 465.69714285714286, "summary": "When the most recent two weeks show a consistent direction, adding a small trend component (beta=0.3) to the last observation captures momentum that pure persistence misses, reducing MAE on the 28 s | Trend-adjusted last observation for short-lag forecasting of weekly California\ninfluenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): If at least 2 observations are available,\n  fo"}, {"node_id": "n015", "status": "PASS", "mae": 870.7970872678128, "summary": "A parametric model with sinusoidal seasonal features and a linear time trend fitted to all available history captures the annual flu cycle and overall level simultaneously, producing a more robust s | Seasonal regression with sin/cos features and linear time trend for\nshort-lag forecasting of weekly California influenza hospital admissions.\n\nMechanism:\n- Short-lag (gap <= 28 days): Fit OLS regres"}, {"node_id": "n033", "status": "PASS", "mae": 683.0448979591838, "summary": "Decomposing the forecast into a short-window local trend projection plus a seasonal correction (the gap between last year's actual and last year's local trend at the same seasonal position) captures | Local Trend with Seasonal Analogue Correction for weekly California influenza\nhospital admissions forecasting.\n\nMechanism:\n- Short-lag (gap <= 28 days):\n  1. Local trend: Take the last K=8 observati"}]
```

# Selected parent result

```json
{"mae": 683.0448979591838, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Local Trend with Seasonal Analogue Correction for weekly California influenza
hospital admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days):
  1. Local trend: Take the last K=8 observations (or all if n<8). Fit OLS
     y = a + b*t on t = arange(K). Project one week ahead:
     trend_proj = a + b*K.
  2. Seasonal correction: Compute analogue_date = target_end_date - 364 days.
     Find the history row closest to analogue_date (must be within 21 days).
     If found, take K observations ending at that row (or all available if
     fewer), fit the same linear trend, and compute
     trend_at_analogue = a2 + b2*K2 where K2 is the number of observations
     used. seasonal_correction = analogue_actual - trend_at_analogue.
  3. forecast = trend_proj + seasonal_correction.

- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364
  days) as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Fallbacks:
- If n < 4, use last observation.
- If no analogue within 21 days, use trend_proj alone.
- Clip to nonnegative.

Rationale: The parent's global OLS over all ~111 rows represents a very slow
drift that cannot capture sharp recent acceleration. The local 8-week trend
captures current momentum, while the seasonal analogue correction captures
the expected level at the target's position in the flu cycle. When the season
is in transition (rapidly rising or falling), this decomposition outperforms
a single global model.

Deviation: None significant. Implementation follows the direction instructions
exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def fit_linear_trend(y, t):
    """Fit OLS y = a + b*t. Returns (a, b)."""
    X = np.column_stack([np.ones(len(y)), t])
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return coeffs[0], coeffs[1]


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28:
        # Short-lag: Local trend + seasonal analogue correction
        if n < 4:
            forecast = last_admissions
        else:
            K = 8
            # Step 1: Local trend from last K observations
            K_use = min(K, n)
            recent_y = df["admissions"].iloc[-K_use:].values.astype(float)
            t = np.arange(K_use, dtype=float)
            a, b = fit_linear_trend(recent_y, t)
            trend_proj = a + b * K_use  # Project one step beyond last obs

            # Step 2: Seasonal correction
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Find closest row to analogue_date
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff = date_diffs.loc[min_diff_idx]

            if min_diff <= pd.Timedelta(days=21):
                # Found analogue within 21 days
                analogue_actual = float(df.loc[min_diff_idx, "admissions"])

                # Take K observations ending at the analogue row
                idx = int(min_diff_idx)
                K2 = min(K, idx + 1)  # Can't use more than available up to that row
                analogue_y = (
                    df["admissions"].iloc[idx - K2 + 1 : idx + 1].values.astype(float)
                )
                t2 = np.arange(K2, dtype=float)
                a2, b2 = fit_linear_trend(analogue_y, t2)
                trend_at_analogue = a2 + b2 * K2

                seasonal_correction = analogue_actual - trend_at_analogue
                forecast = trend_proj + seasonal_correction
            else:
                # No analogue within 21 days, use trend_proj alone
                forecast = trend_proj
    else:
        # Long-lag: annual analogue (parent logic unchanged)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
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
