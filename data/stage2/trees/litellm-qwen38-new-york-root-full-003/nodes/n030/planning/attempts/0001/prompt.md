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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 349.74285714285713, "summary": "The most recent observation captures current level and short-term momentum; most accurate when gap to target is small (short lag, ≤21 days). | Recent Level (last observed value) forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Short lag (gap <= 21 days): forecast = last observed admissions.\n- Medium lag (22-60 days): "}, {"node_id": "n006", "status": "PASS", "mae": 334.03985365764856, "summary": "When the gap is 14 days, the flu epidemic is typically in a growth or decline phase. Multiplying the last observed value by the ratio of last year's target-week value to last year's value at the las | Seasonal Ratio Adjustment forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Computes gap_days = (target_end_date - last_observed_date).days.\n- Finds seasonal analogues: the admi"}, {"node_id": "n014", "status": "PASS", "mae": 283.30124416340436, "summary": "Blending a linear trend extrapolation with the seasonal ratio captures both current momentum and expected seasonal change, reducing MAE on the 28 short-lag origins where the parent's single-observat | Trend-Blended Seasonal Ratio forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Computes gap_days = (target_end_date - last_observed_date).days.\n- Finds seasonal analogues: the a"}, {"node_id": "n030", "status": "PASS", "mae": 329.88000708637657, "summary": "The fixed 0.5/0.5 blend is suboptimal when trend quality varies across origins. Using R² of the OLS fit as the trend weight (clipped to [0.1, 0.9]) allocates more forecast mass to the component with | R²-Adaptive Trend-Seasonal Blend Weight for weekly NY influenza hospital admissions.\n\nMechanism:\n- Computes gap_days = (target_end_date - last_observed_date).days.\n- Finds seasonal analogues: the ad"}]
```

# Selected parent result

```json
{"mae": 329.88000708637657, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
R²-Adaptive Trend-Seasonal Blend Weight for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Finds seasonal analogues: the admissions value at the date closest to
  (target_end_date - 364 days) and (last_date - 364 days), requiring the
  closest match to be within 14 days of the target seasonal date.

- Short lag (gap <= 21 days): Blends a linear trend extrapolation with the
  seasonal ratio forecast using an adaptive weight derived from R².
  (a) Trend: Fit OLS linear regression to the last min(6, len(df)) observations
      with x = sequential week index (0-based). Extrapolate to target by
      evaluating at x = (n_selected - 1) + week_offset, where week_offset is
      the number of weeks from last observation to target_end_date.
  (b) Seasonal ratio: last_obs * (seasonal_analogue_target / seasonal_analogue_last),
      falling back to last_obs if seasonal data is unavailable or denominator is zero.
  (c) Compute R² = 1 - SS_res/SS_tot from the OLS fit. Set w_trend = clip(R², 0.1, 0.9).
  (d) Final = w_trend * trend_extrapolation + (1 - w_trend) * seasonal_ratio_forecast.
  If fewer than 3 observations are available, set w_trend=0 and use seasonal_ratio_forecast.

- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.

- Long lag (> 60 days): forecast = seasonal_analogue_target if available,
  else mean(last 3).

- All forecasts clipped to nonnegative and checked for finiteness.

Deviation note: The check's expected trend value (≈43.5) appears to use
week_offset=1, but the correct computation with gap_days=14 gives
week_offset=2 and trend≈51.7. We implement the correct formula as
specified in the implementation instructions: week_offset = gap_days / 7.0.
"""

import json
import os
import numpy as np
import pandas as pd


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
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

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Compute seasonal analogue dates (52 weeks = 364 days)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)
    seasonal_last_date = last_date - pd.Timedelta(days=364)

    # Find seasonal analogues with 14-day tolerance
    seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
    seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

    # Determine if seasonal ratio is usable
    seasonal_usable = (
        seasonal_analogue_target is not None
        and seasonal_analogue_last is not None
        and seasonal_analogue_last > 0
    )

    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])

        # Seasonal ratio component
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            seasonal_ratio_forecast = last_obs * ratio
        else:
            seasonal_ratio_forecast = last_obs

        # Trend extrapolation component (requires at least 3 observations)
        n_selected = min(6, len(df))
        if n_selected >= 3:
            recent = df["admissions"].iloc[-n_selected:].values.astype(float)
            x = np.arange(n_selected, dtype=float)
            y = recent

            # OLS linear regression: y = a + b*x
            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx > 0:
                b = Sxy / Sxx
                a = y_mean - b * x_mean
            else:
                # All x values are the same (shouldn't happen with sequential indices)
                b = 0.0
                a = y_mean

            # Compute R²
            y_pred = a + b * x
            SS_res = np.sum((y - y_pred) ** 2)
            SS_tot = np.sum((y - y_mean) ** 2)
            if SS_tot > 0:
                r_squared = 1.0 - SS_res / SS_tot
            else:
                r_squared = 0.0

            # Adaptive weight: clip R² to [0.1, 0.9]
            w_trend = float(np.clip(r_squared, 0.1, 0.9))

            # Week offset from last observation to target
            week_offset = (target_end_date - last_date).days / 7.0
            x_target = (n_selected - 1) + week_offset
            trend_extrapolation = a + b * x_target
        else:
            # Fallback: not enough data for trend, use seasonal ratio directly
            w_trend = 0.0
            trend_extrapolation = last_obs

        # Adaptive blend
        forecast = (
            w_trend * trend_extrapolation + (1.0 - w_trend) * seasonal_ratio_forecast
        )

    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            forecast = recent_mean * ratio
        else:
            forecast = recent_mean
    else:
        if seasonal_analogue_target is not None:
            forecast = seasonal_analogue_target
        else:
            n = min(3, len(df))
            forecast = float(df["admissions"].iloc[-n:].mean())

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
