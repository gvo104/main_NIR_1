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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9213.828571428572, "summary": "The influenza season repeats annually with similar timing and magnitude. The value at the same calendar week in the prior year is a strong predictor, especially when the target is in the rising or p | Annual Analogue forecaster for weekly US influenza hospital admissions.\n\nMechanism: The influenza season repeats annually with similar timing and magnitude.\nThe value at the same calendar week in th"}, {"node_id": "n004", "status": "PASS", "mae": 6257.119771428572, "summary": "For short-lag origins (14 days), the current level (last observed value) is a stronger 1-week-ahead predictor than last year's same-week value; for long-lag origins (>100 days), the seasonal pattern | Lag-adaptive persistence-analogue blend for weekly US influenza hospital admissions.\n\nMechanism:\n  - For short-lag origins (lag_days <= 28), the last observed value (persistence)\n    is the stronges"}, {"node_id": "n011", "status": "PASS", "mae": 6187.420823353776, "summary": "Season-to-season magnitude in US influenza admissions varies. By comparing the current season's observed peak (or a fixed reference window) to the prior year's same-period peak, a scale factor can b | Cross-season scale factor for long-lag forecast of weekly US influenza hospital admissions.\n\nMechanism:\n  - For short-lag origins (lag_days <= 100), retains the parent's lag-adaptive\n    persistence"}, {"node_id": "n025", "status": "PASS", "mae": 6423.032133493442, "summary": "For long-lag origins (>100 days), the ratio of the current season's last observation to the same calendar week last year, damped by taking the square root, provides a more robust scale factor than p | Long-lag damped ratio seasonal transfer for weekly US influenza hospital admissions.\n\nMechanism:\n  - For short-lag origins (lag_days <= 100), retains the parent's lag-adaptive\n    persistence-analog"}]
```

# Selected parent result

```json
{"mae": 6423.032133493442, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Long-lag damped ratio seasonal transfer for weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 100), retains the parent's lag-adaptive
    persistence-analogue blend.
  - For long-lag origins (lag_days > 100), computes a damped ratio scale factor:
    1. prior_ref: observation closest to (last_obs_date - 364 days).
    2. If prior_ref > 0 and within 21 days: ratio = persistence / prior_ref;
       damped = sqrt(ratio).
    3. annual: observation closest to (target_end_date - 364 days).
    4. ratio_forecast = damped * annual.
    5. forecast = 0.3 * persistence + 0.7 * ratio_forecast.

  Fallbacks:
    - If prior_ref is 0 or no observation within 21 days of the prior anchor,
      falls back to the parent's peak-based scale factor (clipped to [0.5, 2.0]).
    - If history has 0 rows, output 0.0.
    - Ensure output is finite and nonnegative.

  Rationale: Tail-of-season ratios (e.g., 2337/909 ≈ 2.57) overestimate the
  true seasonal scale (peak ratio ≈ 1.35). The sqrt damping (≈1.60) provides
  a more conservative and robust estimate than the raw ratio or peak-to-peak
  comparison.

  Deviation from plan: None. The implementation follows the selected direction
  exactly, using calendar dates for all lookups.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue: observation closest to (target_end_date - 364 days)
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    closest_idx = date_diffs.idxmin()
    annual = float(df.loc[closest_idx, "admissions"])

    if not math.isfinite(annual):
        annual = persistence

    if lag_days <= 100:
        # Parent's short-lag / mid-lag logic
        if lag_days <= 28:
            w_p = 1.0
        elif lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2
        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * persistence + (1.0 - w_p) * annual
    else:
        # Long-lag branch: damped ratio seasonal transfer
        # Step 1: Find prior_ref = observation closest to (last_obs_date - 364 days)
        prior_anchor = last_obs_date - pd.Timedelta(days=364)
        prior_diffs = (df["date"] - prior_anchor).abs()
        prior_closest_idx = prior_diffs.idxmin()
        prior_ref = float(df.loc[prior_closest_idx, "admissions"])
        prior_ref_date = df.loc[prior_closest_idx, "date"]
        prior_ref_gap = abs((prior_ref_date - prior_anchor).days)

        # Step 2: Compute damped ratio
        if prior_ref > 0 and prior_ref_gap <= 21:
            ratio = persistence / prior_ref
            damped = math.sqrt(ratio)
        else:
            # Fallback: use parent's peak-based scale factor
            damped = None

        if damped is not None:
            # Main mechanism: ratio_forecast = damped * annual
            ratio_forecast = damped * annual
            forecast = 0.3 * persistence + 0.7 * ratio_forecast
        else:
            # Fallback to parent's peak-based scale factor
            n_recent = min(26, len(df))
            recent_df = df.iloc[-n_recent:]
            current_peak = float(recent_df["admissions"].max())
            current_peak_idx = recent_df["admissions"].idxmax()
            current_peak_date = df.loc[current_peak_idx, "date"]

            prior_center = current_peak_date - pd.Timedelta(days=364)
            window_start = prior_center - pd.Timedelta(days=91)
            window_end = prior_center + pd.Timedelta(days=91)

            prior_mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            prior_df = df[prior_mask]

            if len(prior_df) > 0:
                prior_peak = float(prior_df["admissions"].max())
                if prior_peak > 0:
                    scale = current_peak / prior_peak
                    scale = max(0.5, min(2.0, scale))
                else:
                    scale = 1.0
            else:
                scale = 1.0

            scaled_analogue = annual * scale
            forecast = 0.2 * persistence + 0.8 * scaled_analogue

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
