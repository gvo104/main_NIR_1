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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 349.74285714285713, "summary": "The most recent observation captures current level and short-term momentum; most accurate when gap to target is small (short lag, ≤21 days). | Recent Level (last observed value) forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Short lag (gap <= 21 days): forecast = last observed admissions.\n- Medium lag (22-60 days): "}, {"node_id": "n006", "status": "PASS", "mae": 334.03985365764856, "summary": "When the gap is 14 days, the flu epidemic is typically in a growth or decline phase. Multiplying the last observed value by the ratio of last year's target-week value to last year's value at the las | Seasonal Ratio Adjustment forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Computes gap_days = (target_end_date - last_observed_date).days.\n- Finds seasonal analogues: the admi"}, {"node_id": "n015", "status": "PASS", "mae": 345.2255679433629, "summary": "Averaging the seasonal analogue across all available years (offsets 364, 728, 1092 days) reduces variance in the long-lag forecast, which is the dominant signal at 161-203 day horizons, leading to l | Multi-Year Seasonal Average for Long Lag forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Computes gap_days = (target_end_date - last_observed_date).days.\n- Short lag (gap <= 2"}, {"node_id": "n032", "status": "PASS", "mae": 434.9058037763619, "summary": "Averaging the per-week this-year-to-last-year ratio over the last 3-4 weeks (using median) reduces noise in the seasonal adjustment compared to a single-point ratio, improving accuracy when individu | Multi-Week Level Ratio for Short Lag forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Computes gap_days = (target_end_date - last_observed_date).days.\n- Short lag (gap <= 21 da"}]
```

# Selected parent result

```json
{"mae": 434.9058037763619, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Multi-Week Level Ratio for Short Lag forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days):
  a) Compute seasonal_target_date = target_end_date - 364 days. Find seasonal_target_value via nearest observation within 14-day tolerance.
  b) For each of the last K=4 weeks in the history (most recent first), compute last_year_date = this_week_date - 364 days. Find the nearest observation to last_year_date within 14-day tolerance. If both this_week_value and last_year_value exist and last_year_value > 0, record ratio_i = this_week_value / last_year_value.
  c) If at least 2 valid ratios are found and seasonal_target_value is available: forecast = seasonal_target_value * median(ratios).
  d) If fewer than 2 valid ratios but seasonal_target_value and seasonal_last_value (at last_obs_date - 364) are available and seasonal_last_value > 0: fall back to parent's single-point ratio: forecast = last_obs * (seasonal_target_value / seasonal_last_value).
  e) If no seasonal data at all: forecast = last_obs.
- Medium lag (22-60 days): parent's logic unchanged (mean of last 3 * seasonal ratio).
- Long lag (> 60 days): parent's multi-year seasonal average logic unchanged.
- All forecasts clipped to nonnegative and checked for finiteness.

Applicability: The multi-week median ratio for short lag reduces noise compared to a
single-point ratio, especially when individual weeks are near zero or the epidemic
is in a rapidly changing phase. The medium and long lag branches are preserved from
the validated parent.

Deviation from parent: The parent used a single-point ratio (last_obs * seasonal_target /
seasonal_last) for short lag. This implementation computes per-week ratios for the last 4
weeks and uses the median, which is more robust to noisy or near-zero individual weeks.
"""

import json
import os
import pandas as pd
import numpy as np


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    idx = diffs.idxmin()
    return float(df["admissions"].iloc[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for zero observations
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days > 60:
        # Multi-year seasonal average for long lag (parent logic unchanged)
        values = []
        for offset in [364, 728, 1092]:
            seasonal_date = target_end_date - pd.Timedelta(days=offset)
            val = find_seasonal_analogue(df, seasonal_date)
            if val is not None:
                values.append(val)
        if len(values) > 0:
            forecast = float(np.mean(values))
        else:
            n = min(3, len(df))
            forecast = float(df["admissions"].iloc[-n:].mean())
    elif gap_days <= 21:
        # Short lag: Multi-week level ratio
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_target_value = find_seasonal_analogue(df, seasonal_target_date)

        # Compute per-week ratios for last K=4 weeks (most recent first)
        K = 4
        n_weeks = min(K, len(df))
        ratios = []

        for i in range(n_weeks):
            week_idx = len(df) - 1 - i
            this_week_date = df["date"].iloc[week_idx]
            this_week_value = float(df["admissions"].iloc[week_idx])
            last_year_date = this_week_date - pd.Timedelta(days=364)
            last_year_value = find_seasonal_analogue(df, last_year_date)

            if last_year_value is not None and last_year_value > 0:
                ratios.append(this_week_value / last_year_value)

        if len(ratios) >= 2 and seasonal_target_value is not None:
            forecast = seasonal_target_value * float(np.median(ratios))
        else:
            # Fallback: parent's single-point ratio
            seasonal_last_date = last_date - pd.Timedelta(days=364)
            seasonal_last_value = find_seasonal_analogue(df, seasonal_last_date)

            seasonal_usable = (
                seasonal_target_value is not None
                and seasonal_last_value is not None
                and seasonal_last_value > 0
            )

            last_obs = float(df["admissions"].iloc[-1])
            if seasonal_usable:
                ratio = seasonal_target_value / seasonal_last_value
                forecast = last_obs * ratio
            else:
                forecast = last_obs
    else:
        # Medium lag (22-60 days): parent logic unchanged
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_last_date = last_date - pd.Timedelta(days=364)

        seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
        seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

        seasonal_usable = (
            seasonal_analogue_target is not None
            and seasonal_analogue_last is not None
            and seasonal_analogue_last > 0
        )

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            forecast = recent_mean * ratio
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 334.03985365764856, "node_id": "n006"}, {"mae": 345.2255679433629, "node_id": "n015"}, {"mae": 434.9058037763619, "node_id": "n032"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
