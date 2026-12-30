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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 278.51646258503405, "summary": "Short-term momentum: during seasonal ramp or decline, admissions follow an approximately linear trajectory over 4-6 weeks. Primary signal is the slope of recent observations. Most reliable in short_ | Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Take the last min(6, available) observations from history.csv.\n  - Fit a linear trend y = a + b*x"}, {"node_id": "n006", "status": "PASS", "mae": 242.7112925170068, "summary": "The parent's linear trend extrapolation fails in long-lag regimes (predicts ~0 for November from a declining spring trend) and adds noise in short-lag. Same-week-last-year (SWLY) provides the correc | Same-Week-Last-Year (SWLY) with Lag-Adaptive Blending for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  1. Compute swly_date = target_end_date - 364 days (one year in weeks).\n  2. Fin"}, {"node_id": "n015", "status": "PASS", "mae": 233.05137414965986, "summary": "When last year's season and this year's recent trajectory are in the same phase (both rising or both falling), the SWLY value is a reliable anchor for the seasonal level, so increase its weight to 0 | Phase-Adaptive SWLY/Trend Blend Weight for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  1. Compute swly_date = target_end_date - 364 days (one year in weeks).\n  2. Find the row in hi"}, {"node_id": "n032", "status": "PASS", "mae": 402.75360265399314, "summary": "The parent's additive blend discards the relative intensity signal: this year's season is running at a consistent fraction of last year's. A multiplicative ratio (this_year/last_year at matching wee | Multiplicative Seasonal Ratio (YoY Scaling) for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  1. Compute swly_date = target_end_date - 364 days (one year in weeks).\n  2. Find the clos"}]
```

# Selected parent result

```json
{"mae": 402.75360265399314, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Multiplicative Seasonal Ratio (YoY Scaling) for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days (one year in weeks).
  2. Find the closest history row within ±7 days of swly_date as swly_value.
  3. For each of the last 3 observations in history, compute its SWLY counterpart (date - 364 days)
     and find the closest history row within ±7 days.
  4. For each pair where both values exist and last_year_value > 0, compute ratio = this_year_value / last_year_value.
  5. If at least 1 valid ratio exists: avg_ratio = mean(ratios). forecast = swly_value * avg_ratio.
  6. If no valid ratios (all last_year values are 0 or missing):
     - Short-lag (lag <= 60): fall back to parent's phase-adaptive additive blend.
     - Long-lag (lag > 60): use swly_value directly.
  7. If swly_value is None, use trend forecast.
  8. Clamp forecast to >= 0.

Applicability:
  - In short-lag origins where both this year's and last year's seasons are in the same phase,
    the multiplicative ratio directly captures the relative intensity (e.g., this year running at
    63% of last year's level).
  - This should outperform additive blending when the season tracks last year's shape at a different amplitude.

Deviation from parent:
  - Replaces the phase-adaptive additive blend with a multiplicative YoY ratio approach as the primary mechanism.
  - Retains the parent's trend fallback and phase-adaptive blend as secondary fallbacks.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_idx(history, target_date, tol_days=7):
    """Find the index label of the closest row in history to target_date within tol_days.
    Returns None if no row is within tolerance."""
    date_diffs = (history["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=tol_days):
        return min_diff_idx
    return None


def compute_trend(history, target_end_date):
    """Compute linear trend forecast from last min(6, n) observations, extrapolated to target_end_date."""
    n = len(history)
    last_obs_value = float(history["admissions"].iloc[-1])
    n_use = min(6, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        return max(0.0, last_obs_value), 0.0

    y = recent["admissions"].values.astype(float)
    x = np.arange(n_use, dtype=float)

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
    trend_forecast = a + b * (n_use - 1 + weeks_ahead)
    trend_forecast = max(0.0, trend_forecast)
    return trend_forecast, b


def phase_adaptive_blend(
    history, target_end_date, swly_value, swly_idx, trend_forecast, this_year_slope
):
    """Parent's phase-adaptive additive blend as fallback when no valid YoY ratios exist."""
    last_obs_date = history["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    if lag_days > 60:
        return swly_value

    last_year_slope = None
    swly_date = target_end_date - pd.Timedelta(days=364)
    neighbor_mask = (history["date"] - swly_date).abs() <= pd.Timedelta(days=14)
    neighbor_mask.loc[swly_idx] = False
    neighbors = history[neighbor_mask]

    if len(neighbors) >= 1:
        neighbor_date_diffs = (neighbors["date"] - swly_date).abs()
        closest_neighbor_idx = neighbor_date_diffs.idxmin()
        neighbor_date = history.loc[closest_neighbor_idx, "date"]
        neighbor_value = float(history.loc[closest_neighbor_idx, "admissions"])
        weeks_between = abs((neighbor_date - swly_date).days) / 7.0

        if weeks_between > 0:
            if neighbor_date < swly_date:
                last_year_slope = (swly_value - neighbor_value) / weeks_between
            else:
                last_year_slope = (neighbor_value - swly_value) / weeks_between

    if last_year_slope is None or abs(last_year_slope) < 3 or abs(this_year_slope) < 3:
        swly_weight = 0.5
    elif np.sign(last_year_slope) == np.sign(this_year_slope):
        swly_weight = 0.6
    else:
        swly_weight = 0.4

    return swly_weight * swly_value + (1 - swly_weight) * trend_forecast


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"]).reset_index(
        drop=True
    )
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Step 1: Find SWLY value
    swly_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest_idx(history, swly_date, tol_days=7)

    if swly_idx is not None:
        swly_value = float(history.loc[swly_idx, "admissions"])
    else:
        swly_value = None

    # Step 2: Compute trend forecast
    trend_forecast, this_year_slope = compute_trend(history, target_end_date)

    # Step 3: Compute YoY ratios from last 3 observations
    ratios = []
    if swly_value is not None:
        last_3 = history.iloc[-3:]
        for idx in last_3.index:
            obs_date = history.loc[idx, "date"]
            obs_value = float(history.loc[idx, "admissions"])
            counterpart_date = obs_date - pd.Timedelta(days=364)
            counterpart_idx = find_closest_idx(history, counterpart_date, tol_days=7)
            if counterpart_idx is not None:
                last_year_value = float(history.loc[counterpart_idx, "admissions"])
                if last_year_value > 0:
                    ratio = obs_value / last_year_value
                    ratios.append(ratio)

    # Step 4: Generate forecast
    lag_days = (target_end_date - last_obs_date).days

    if swly_value is None:
        # No SWLY available, use trend
        forecast = trend_forecast
    elif len(ratios) >= 1:
        # Valid ratios exist, use multiplicative YoY scaling
        avg_ratio = float(np.mean(ratios))
        forecast = swly_value * avg_ratio
    else:
        # No valid ratios, fall back
        if lag_days > 60:
            forecast = swly_value
        else:
            forecast = phase_adaptive_blend(
                history,
                target_end_date,
                swly_value,
                swly_idx,
                trend_forecast,
                this_year_slope,
            )

    # Step 5: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"message": "invalid direction fields", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
