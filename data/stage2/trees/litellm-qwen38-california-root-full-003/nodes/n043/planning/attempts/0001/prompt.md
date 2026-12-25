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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 839.6479389901948, "summary": "A parametric model with annual and semi-annual sinusoidal components plus linear trend captures the seasonal shape and predicts well at any target date, even when recent data is stale. | Harmonic Regression with Annual Sinusoidal Cycle for weekly California influenza\nhospital admissions forecasting.\n\nModel: y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)\n              + b4*sin"}, {"node_id": "n009", "status": "PASS", "mae": 436.27131634148066, "summary": "Holt-Winters jointly estimates level, trend, and 52-week seasonal components via local exponential smoothing. Unlike the harmonic model's global sinusoid, it adapts the seasonal shape to recent hist | Holt-Winters additive seasonal exponential smoothing (period=52) for weekly\nCalifornia influenza hospital admissions forecasting.\n\nModel: Exponential smoothing with additive damped trend and additiv"}, {"node_id": "n020", "status": "PASS", "mae": 482.592574262703, "summary": "For short-lag origins (14 days), the damped-trend HW model under-predicts during rapid seasonal onset because the damping factor attenuates the trend. Blending with the seasonal naive (last year sam | Blend Holt-Winters with seasonal naive anchor for weekly California influenza\nhospital admissions forecasting.\n\nMechanism:\n- For histories with >= 104 rows (2 full seasons): fit ExponentialSmoothing"}, {"node_id": "n043", "status": "PASS", "mae": 422.05542752325374, "summary": "The seasonal naive is informative when the current season is tracking stably (flat recent trend) but harmful during rapid onset or decline. Gating the blend on recent trend strength (coefficient of  | Trend-gated blend: Holt-Winters with seasonal naive anchor, gated on recent trend strength.\n\nMechanism:\n- Read task.json and history.csv.\n- Compute target_lag_days = (target_end_date - last_observed"}]
```

# Selected parent result

```json
{"mae": 422.05542752325374, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Trend-gated blend: Holt-Winters with seasonal naive anchor, gated on recent trend strength.

Mechanism:
- Read task.json and history.csv.
- Compute target_lag_days = (target_end_date - last_observed_date).days
- Compute target_lag_weeks = max(1, round(target_lag_days / 7))
- Compute seasonal_naive: observation closest to (target_end_date - 364 days), if within 21 days.
- If n >= 104: fit ExponentialSmoothing (additive damped trend, additive 52-week seasonal, estimated init).
- Compute trend_strength: CV of last 4 values (std / max(mean, 1)). If n < 4, CV = 1.0.
- Decision logic:
  - If target_lag_days <= 14 AND HW available:
    - If CV > 0.25 (strong trend): prediction = HW forecast (no blend)
    - Else (flat): if seasonal_naive available, prediction = 0.6*HW + 0.4*seasonal_naive; else HW
  - If target_lag_days > 14 OR n < 104: prediction = seasonal_naive if available, else mean(y)
- Clip to max(0, prediction); ensure finite with fallback mean(y).

Rationale:
During rapid seasonal onset or decline (high CV of recent values), the damped-trend HW model
is more responsive and the seasonal naive from last year may be misleading (e.g., last year's
peak was at a different magnitude). In stable/flat periods (low CV), the seasonal naive provides
a useful anchor from the same season last year, and blending helps.

Deviation from parent: The parent always blended 0.6*HW + 0.4*seasonal_naive when both were
available. This version gates the blend on recent trend strength, using pure HW when the recent
trend is strong (CV > 0.25) to avoid pulling the forecast toward a potentially uninformative
seasonal anchor during rapid changes.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days
    target_lag_weeks = max(1, round(target_lag_days / 7))

    # Compute seasonal naive anchor
    seasonal_naive = None
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs = np.abs((dates - target_minus_52w).days).values
    idx_sn = int(np.argmin(date_diffs))
    if date_diffs[idx_sn] <= 21:
        seasonal_naive = float(y[idx_sn])

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    hw_forecast = None
    if n >= 104:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fitted = model.fit()
            forecast = fitted.forecast(target_lag_weeks)
            hw_forecast = float(forecast[-1])
        except Exception:
            hw_forecast = None

    # Compute trend strength: CV of last 4 values
    if n >= 4:
        last4 = y[-4:]
        cv = float(np.std(last4)) / max(float(np.mean(last4)), 1.0)
    else:
        cv = 1.0

    # Decision logic
    if target_lag_days <= 14 and hw_forecast is not None and np.isfinite(hw_forecast):
        if cv > 0.25:
            # Strong trend: use pure HW
            prediction = hw_forecast
        else:
            # Flat: blend with seasonal naive if available
            if seasonal_naive is not None:
                prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive
            else:
                prediction = hw_forecast
    else:
        # Long lag or insufficient data for HW
        if seasonal_naive is not None:
            prediction = seasonal_naive
        else:
            prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
