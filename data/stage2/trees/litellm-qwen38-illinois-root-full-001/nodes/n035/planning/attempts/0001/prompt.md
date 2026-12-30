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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 278.51646258503405, "summary": "Short-term momentum: during seasonal ramp or decline, admissions follow an approximately linear trajectory over 4-6 weeks. Primary signal is the slope of recent observations. Most reliable in short_ | Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Take the last min(6, available) observations from history.csv.\n  - Fit a linear trend y = a + b*x"}, {"node_id": "n007", "status": "PASS", "mae": 252.94453392927645, "summary": "Fitting a full seasonal model (period=52) to the entire history captures the annual flu cycle and recent level/trend simultaneously. For the 28 short-lag origins, this should outperform both persist | Holt-Winters Additive Seasonal Exponential Smoothing for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Read history.csv and task.json. Parse target_end_date.\n  - Sort history by dat"}, {"node_id": "n016", "status": "PASS", "mae": 308.4973067854108, "summary": "For long-lag origins (161-203 days), directly looking up last year's same-date value and scaling by the ratio of this year's most recent observation to last year's same-period observation captures t | Seasonal Naive with YoY Peak Scaling for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Read history.csv and task.json. Parse target_end_date.\n  - Sort history by date, deduplicate.\n"}, {"node_id": "n035", "status": "PASS", "mae": 434.2256829221681, "summary": "Averaging the year-over-year ratio over the last 3-4 available weeks (instead of a single point) reduces variance in the scale factor, producing a more stable forecast. For short-lag origins, this s | Multi-Week YoY Ratio Seasonal Naive for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Read history.csv and task.json. Parse target_end_date.\n  - Sort history by date, deduplicate.\n "}]
```

# Selected parent result

```json
{"mae": 434.2256829221681, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Multi-Week YoY Ratio Seasonal Naive for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate.
  - Compute target_last_year = target_end_date - 364 days.
  - Find ly_target: the admissions value in history closest to target_last_year (within +/-7 days).
  - For the last min(4, n_obs) observations in history, compute for each:
    - ly_date = obs_date - 364 days
    - Find closest history value within +/-7 days
    - If found and > 0, compute ratio = obs_value / ly_value
  - Compute scale = mean of all valid ratios. If no valid ratios, scale = 1.0.
  - forecast = ly_target * scale.
  - Clamp to max(0, forecast).
  - Fallback: if ly_target is not found (no row within 7 days of target_last_year),
    use Holt-Winters additive seasonal (period=52) if n_obs>=105, else damped trend.

Applicability:
  - Averaging the YoY ratio over multiple weeks reduces variance compared to the single-point
    ratio used by the parent. This is particularly beneficial when the most recent week's
    ratio is an outlier due to weekly noise or the tail of a seasonal decline.
  - For long-lag origins, the multi-week ratio better represents the overall seasonal intensity
    shift between years rather than just the instantaneous ratio at the tail.
  - For short-lag origins, it smooths out weekly noise in the ratio.

Deviation from planner:
  - None material. The implementation follows the planner's instructions directly.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest_value(history, target_date, tolerance_days=7):
    """Find the admissions value in history closest to target_date within tolerance.

    Returns None if no row is within the tolerance window.
    """
    diffs = (history["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=tolerance_days):
        idx = diffs.idxmin()
        return float(history.loc[idx, "admissions"])
    return None


def holt_winters_fallback(history, target_end_date):
    """Holt-Winters fallback when seasonal naive is unavailable."""
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)
    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        return float(y[-1])

    if n_obs >= 105:
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
    else:
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

    return max(0.0, forecast)


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    n_obs = len(history)

    # Compute target_last_year = target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)

    # Find ly_target: value from last year near the target date
    ly_target = find_closest_value(history, target_last_year, tolerance_days=7)

    if ly_target is None:
        # Fallback: history too short to cover last year's target date
        forecast = holt_winters_fallback(history, target_end_date)
    else:
        # Multi-week YoY ratio: use last min(4, n_obs) observations
        n_ratio_weeks = min(4, n_obs)
        recent = history.iloc[-n_ratio_weeks:]

        ratios = []
        for _, row in recent.iterrows():
            obs_date = row["date"]
            obs_value = float(row["admissions"])
            ly_date = obs_date - pd.Timedelta(days=364)
            ly_value = find_closest_value(history, ly_date, tolerance_days=7)
            if ly_value is not None and ly_value > 0:
                ratios.append(obs_value / ly_value)

        if ratios:
            scale = float(np.mean(ratios))
        else:
            scale = 1.0

        forecast = ly_target * scale

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 252.94453392927645, "node_id": "n007"}, {"mae": 308.4973067854108, "node_id": "n016"}, {"mae": 434.2256829221681, "node_id": "n035"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
