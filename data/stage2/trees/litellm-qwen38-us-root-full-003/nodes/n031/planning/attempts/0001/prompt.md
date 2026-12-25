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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 7089.663265306122, "summary": "In the short-lag regime (≤28 days), the most recent weeks capture the current seasonal trajectory. A linear fit on the last 6-8 weeks, extrapolated to the target date, tracks the rising or falling p | Recent Linear Trend Extrapolation for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target within 28 days of last observation): Fit OLS linear\n  trend on the last min(8, l"}, {"node_id": "n006", "status": "PASS", "mae": 10488.507885815605, "summary": "Replacing fixed-window OLS with Holt's double exponential smoothing (adaptive level and trend) will reduce MAE on the 28 short-lag origins because it weights recent observations more heavily and ada | Holt's Double Exponential Smoothing for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (gap_days <= 28): Apply Holt's method (alpha=0.3, beta=0.1)\n  over the full history. F"}, {"node_id": "n014", "status": "PASS", "mae": 4946.142151755334, "summary": "The ratio of last year's target-week value to last year's same-lag-week value captures the seasonal acceleration or deceleration. Multiplying the current observation by this ratio yields a forecast  | Seasonal Ratio Adjustment for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (gap_days <= 28): Compute the ratio of last year's\n  target-week value to last year's same-lag-w"}, {"node_id": "n031", "status": "PASS", "mae": 5042.635008898191, "summary": "The parent long-lag branch uses only last year's target-week analogue and ignores the level change between the latest available season and the prior season. A small damped year-over-year scale from  | Long-lag damped year-over-year season scale for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (gap_days <= 28): Seasonal ratio adjustment (preserved from parent).\n  predict"}]
```

# Selected parent result

```json
{"mae": 5042.635008898191, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Long-lag damped year-over-year season scale for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Seasonal ratio adjustment (preserved from parent).
  prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
  where obs_a = closest to (target_end_date - 364 days),
        obs_b = closest to (last_obs_date - 364 days).
  If obs_b_admissions == 0, fallback to last_obs_admissions.

- Long-lag regime (gap_days > 28): Annual analogue with damped YoY scale.
  base = observation closest to (target_end_date - 364 days), if within 28 days.
  scale = damped year-over-year ratio from last observation to its one-year-ago counterpart.
  raw = current / prior, where current = last_obs_admissions,
        prior = observation closest to (last_obs_date - 364 days), if within 28 days.
  scale = 1 + 0.25 * (raw - 1), clamped to [0.80, 1.25].
  prediction = base * scale.
  If base not found (no row within 28 days), prediction = 0.0.
  If prior not valid, prior_admissions == 0, or current/prior nonfinite, scale = 1.0.

Applicability: The damped YoY scale captures level changes between seasons
(e.g., a season that is trending higher or lower than the prior year) without
overreacting to a single noisy week. The 0.25 damping factor and [0.80, 1.25]
clamp prevent extreme adjustments.

Deviation from parent: The long-lag branch now applies a damped YoY scale to
the annual analogue instead of using it raw. This should improve the 7 long-lag
origins when seasonal level is trending.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue with damped YoY scale
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                base = float(history["admissions"].iloc[idx])

                # Compute damped YoY scale
                prior_date = last_obs_date - pd.Timedelta(days=364)
                diffs_prior = (history["date"] - prior_date).abs()
                idx_prior = diffs_prior.idxmin()
                min_diff_prior = diffs_prior.iloc[idx_prior]

                if (
                    min_diff_prior <= pd.Timedelta(days=28)
                    and float(history["admissions"].iloc[idx_prior]) > 0
                ):
                    prior_admissions = float(history["admissions"].iloc[idx_prior])
                    raw = last_obs_admissions / prior_admissions
                    if np.isfinite(raw):
                        scale = 1.0 + 0.25 * (raw - 1.0)
                        scale = float(np.clip(scale, 0.80, 1.25))
                    else:
                        scale = 1.0
                else:
                    scale = 1.0

                prediction = base * scale
            else:
                prediction = 0.0
        else:
            # Short-lag: seasonal ratio adjustment (preserved from parent)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            if obs_b_admissions > 0:
                prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
            else:
                prediction = last_obs_admissions

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
