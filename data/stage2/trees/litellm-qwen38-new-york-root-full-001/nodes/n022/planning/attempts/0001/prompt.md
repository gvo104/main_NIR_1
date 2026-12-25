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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 349.74285714285713, "summary": "The most recent observation is the best single estimate of the current level. In short_lag (14-day gap), the last value (55) reflects the current state of season onset and is a reasonable 2-week-ahe | Persistence forecast with seasonal-naive fallback for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days,\n    use the last ob"}, {"node_id": "n004", "status": "PASS", "mae": 334.0398536576485, "summary": "When gap ≤ 28 days, scaling last year's seasonal value by the ratio of this year's last observation to last year's same-period observation better captures the expected 2-week-ahead level than pure p | Seasonal-ratio short-lag forecast for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):\n    1. Compute t"}, {"node_id": "n010", "status": "PASS", "mae": 278.76921646984357, "summary": "When flu admissions show a strong recent trend (rising or falling), the proportional seasonal ratio assumes this year's trajectory shape mirrors last year's exactly. Blending with a linear trend ext | Trend-blended seasonal ratio forecast for weekly NY influenza admissions.\n\nMechanism:\n  - If gap_days <= 28 (short-lag branch):\n    1. Compute seasonal_ratio_pred: find observation closest to target"}, {"node_id": "n022", "status": "EXECUTION_ERROR", "mae": null, "summary": "A statsmodels ETS model with multiplicative seasonality (52-week period) and damped trend captures the joint level-trend-seasonal structure using all available history, reducing sensitivity to indiv | Multiplicative ETS forecast for weekly NY influenza admissions.\n\nMechanism:\n  - If gap_days <= 28 (short-lag branch):\n    a. If n >= 104 (at least 2 full 52-week seasons): fit statsmodels ETS with\n "}]
```

# Selected parent result

```json
{"mae": null, "status": "ERROR", "successful_weeks": 0, "total_weeks": 35, "error_category": "execution", "error_messages": ["Traceback (most recent call last):\n  File \"/workspace/.stage0-773e54c9aaa84d42ad69c4d3953315e3.py\", line 32, in <module>\n    from statsmodels.tsa.statespace.exponential_smoothing import ETS\nImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-e34bcd2bd2dd4b5584131f888744a576.py\", line 32, in <module>\n    from statsmodels.tsa.statespace.exponential_smoothing import ETS\nImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-875c7eae08af47019db8e676f6fd69a5.py\", line 32, in <module>\n    from statsmodels.tsa.statespace.exponential_smoothing import ETS\nImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)\n\nContainer exited with status 1."]}
```

# Selected parent source

```python
"""
Multiplicative ETS forecast for weekly NY influenza admissions.

Mechanism:
  - If gap_days <= 28 (short-lag branch):
    a. If n >= 104 (at least 2 full 52-week seasons): fit statsmodels ETS with
       trend='add', seasonal='mul', seasonal_periods=52, damped_trend=True,
       initialization_method='mle'. A +1.0 offset is added to all observations
       to ensure strict positivity (required for multiplicative seasonality).
       Forecast steps = max(1, round(gap_days/7)). The offset is subtracted
       from the forecast.
    b. If n < 104 or ETS fails (exception or non-convergence or non-finite
       forecast): fall back to parent's mechanism (seasonal ratio + 6-point
       linear trend, 50/50 blend).
    c. Clamp: prediction = max(0, forecast).
  - If gap_days > 28 (long-lag branch): seasonal naive (value closest to
    target_end_date - 364 days).
  - Final clamp: max(0, prediction). Non-finite values fall back to last_val.

Deviation from plan: Added a +1.0 offset to all observations before fitting ETS
to handle zero values. Multiplicative seasonality in statsmodels ETS can produce
non-finite results or fail to converge when observations contain zeros (as seen
in the control input with a 0 on 2024-10-12). The offset is subtracted from the
forecast before clamping. This is a standard technique for ETS with multiplicative
seasonality when zeros are present in the data.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.exponential_smoothing import ETS


def parent_short_lag(df, target_end_date, last_date, last_val, gap_days):
    """Parent's short-lag mechanism: seasonal ratio + 6-point linear trend, 50/50 blend."""
    n = len(df)

    # Seasonal ratio component
    target_last_year = target_end_date - pd.Timedelta(days=364)
    diffs_seasonal = (df["date"] - target_last_year).abs()
    idx_seasonal = diffs_seasonal.idxmin()
    seasonal_val = float(df["admissions"].iloc[idx_seasonal])

    last_obs_last_year = last_date - pd.Timedelta(days=364)
    diffs_recent = (df["date"] - last_obs_last_year).abs()
    idx_recent = diffs_recent.idxmin()
    recent_last_year = float(df["admissions"].iloc[idx_recent])

    if recent_last_year > 0:
        ratio = last_val / recent_last_year
        seasonal_ratio_pred = seasonal_val * ratio
    else:
        seasonal_ratio_pred = last_val

    # Trend component
    if n >= 3:
        k = min(6, n)
        recent = df["admissions"].iloc[-k:].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = recent.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (recent - y_mean))

        if Sxx > 0:
            slope = Sxy / Sxx
            intercept = y_mean - slope * x_mean
            target_idx = (k - 1) + gap_days / 7.0
            trend_pred = intercept + slope * target_idx
        else:
            trend_pred = recent[-1]

        trend_pred = max(0.0, trend_pred)
        prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred
    else:
        prediction = seasonal_ratio_pred

    return prediction


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    n = len(df)

    gap_days = (target_end_date - last_date).days

    if gap_days <= 0:
        # Target is at or before last observation; use last value
        prediction = last_val
    elif gap_days <= 28:
        # Short-lag branch
        if n >= 104:
            # Try ETS with multiplicative seasonality
            try:
                offset = 1.0
                series = df["admissions"].values.astype(float) + offset

                model = ETS(
                    series,
                    trend="add",
                    seasonal="mul",
                    seasonal_periods=52,
                    damped_trend=True,
                    initialization_method="mle",
                )
                result = model.fit(disp=False)

                if result.converged:
                    steps = max(1, round(gap_days / 7.0))
                    forecast = result.forecast(steps)
                    prediction = float(forecast[-1]) - offset
                    if not np.isfinite(prediction):
                        prediction = parent_short_lag(
                            df, target_end_date, last_date, last_val, gap_days
                        )
                else:
                    prediction = parent_short_lag(
                        df, target_end_date, last_date, last_val, gap_days
                    )
            except Exception:
                prediction = parent_short_lag(
                    df, target_end_date, last_date, last_val, gap_days
                )
        else:
            # Not enough data for ETS, use parent's mechanism
            prediction = parent_short_lag(
                df, target_end_date, last_date, last_val, gap_days
            )
    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Final validation and clamping
    if not np.isfinite(prediction):
        prediction = last_val
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
