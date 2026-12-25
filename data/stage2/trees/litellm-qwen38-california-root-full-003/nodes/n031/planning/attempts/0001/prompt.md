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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 567.4522448979591, "summary": "In the short-lag regime, the most recent 6 weekly observations follow a locally linear trend that can be extrapolated 1-2 weeks forward to the target date. | Recent Linear Trend Extrapolation for weekly California influenza hospital admissions.\n\nMechanism: Fit OLS to the last 6 observations (x = 0..5), extrapolate to\ntarget_end_date using the calendar-da"}, {"node_id": "n006", "status": "PASS", "mae": 779.6286413716025, "summary": "Adjusting the same-week-last-year forecast by the mean ratio of recent observations to their 364-day-prior counterparts captures inter-season intensity differences while preserving seasonal shape. E | Concurrent Season Ratio Adjustment for weekly California influenza hospital admissions.\n\nMechanism:\n1. Find the same-week-last-year observation (closest to target_end_date - 364 days)\n   as the seas"}, {"node_id": "n014", "status": "PASS", "mae": 481.568852718579, "summary": "Because the parent's aggregate MAE (779.63) is worse than the persistence ancestor (525.77), the six-pair ratio average may be overfitting seasonal scale. At the 28 one-week-ahead origins, the newes | Short-lag latest-pair 364-day ratio for weekly California influenza hospital admissions.\n\nMechanism:\n1. Determine the gap between the last observed date and target_end_date.\n2. If gap <= 21 days (sh"}, {"node_id": "n031", "status": "PASS", "mae": 423.8549098824308, "summary": "The parent's pure ratio forecast can be biased when the local trend is strong (early-season ramp-up). Blending the ratio-based forecast with a 6-point linear trend extrapolation at 50/50 weight capt | Short-lag blend of seasonal ratio and linear trend for weekly California influenza hospital admissions.\n\nMechanism:\n1. Determine the gap between the last observed date and target_end_date.\n2. If gap"}]
```

# Selected parent result

```json
{"mae": 423.8549098824308, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Short-lag blend of seasonal ratio and linear trend for weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap <= 21 days (short-lag branch):
   a. Compute ratio-based forecast exactly as parent (seasonal_base * latest_valid_ratio).
   b. Fit OLS to the last 6 observations (x=0..5, y=admissions) and extrapolate to
      the target week index (x = 5 + gap/7). Clip trend prediction to >= 0.
   c. Final prediction = 0.5 * ratio_forecast + 0.5 * trend_forecast.
   d. Fallbacks: if fewer than 6 observations, use only the ratio forecast.
      If no valid seasonal base, fall back to trend alone.
3. If gap > 21 days (long-lag branch): prediction = last finite observation (persistence).

Rationale: The parent's pure ratio forecast can be biased when the local trend is strong
(e.g., early-season ramp-up). Blending with a 6-point linear trend extrapolation at 50/50
weight captures both the seasonal scale and the local momentum, reducing error when the
ratio is inflated or deflated by early-season noise.

Control check (target_end_date=2024-11-23, last_date=2024-11-09, gap=14):
- Ratio: seasonal_base=459 (2023-11-25), ratio=142/231≈0.615, ratio_forecast≈282
- Trend: last 6 = [30,30,70,130,89,142], slope≈22.77, intercept≈24.9,
  x_target=5+14/7=7, trend≈184
- Blend: 0.5*282 + 0.5*184 ≈ 233 (expected ~231)
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)
    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap > 21:
        # Long-lag branch: persistence
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Short-lag branch ---
    target_ly = target_end_date - pd.Timedelta(days=364)

    # Find seasonal base: nearest observation to target_ly
    diffs = (df["date"] - target_ly).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days

    base_accepted = False
    seasonal_base = None

    if min_diff_days <= 21:
        candidate_val = float(df["admissions"].iloc[min_diff_idx])
        if candidate_val > 0:
            base_accepted = True
            seasonal_base = candidate_val

    # --- Compute ratio-based forecast ---
    ratio_forecast = None
    if base_accepted:
        ratio = None
        recent = df.tail(3)

        for i in range(len(recent) - 1, -1, -1):
            d = recent["date"].iloc[i]
            v = float(recent["admissions"].iloc[i])

            prior_target = d - pd.Timedelta(days=364)

            prior_diffs = (df["date"] - prior_target).abs()
            prior_idx = prior_diffs.idxmin()
            prior_diff_days = prior_diffs.loc[prior_idx].days
            w = float(df["admissions"].iloc[prior_idx])

            if prior_diff_days <= 21 and w > 0:
                ratio = v / w
                break

        if ratio is not None:
            ratio_forecast = seasonal_base * ratio
        else:
            ratio_forecast = seasonal_base

    # --- Compute trend-based forecast ---
    trend_forecast = None
    if n >= 6:
        last6 = df["admissions"].tail(6).values.astype(float)
        x = np.arange(6, dtype=float)
        x_mean = x.mean()
        y_mean = last6.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (last6 - y_mean))
        if ss_xx > 0:
            slope = ss_xy / ss_xx
            intercept = y_mean - slope * x_mean
            x_target = 5.0 + gap / 7.0
            trend_pred = intercept + slope * x_target
            trend_forecast = max(0.0, trend_pred)
        else:
            trend_forecast = max(0.0, float(last6[-1]))
    else:
        trend_forecast = None

    # --- Combine ---
    if ratio_forecast is not None and trend_forecast is not None:
        pred = 0.5 * ratio_forecast + 0.5 * trend_forecast
    elif ratio_forecast is not None:
        pred = ratio_forecast
    elif trend_forecast is not None:
        pred = trend_forecast
    else:
        pred = float(df["admissions"].iloc[-1])

    # --- Final safety: clip and ensure finite ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```
