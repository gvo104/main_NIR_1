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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 532.7142857142857, "summary": "Flu admissions are strongly seasonal with a ~52-week cycle. The value from the same calendar period in the prior year is a robust baseline for the target week, regardless of the observation lag. Thi | Seasonal naive forecast: annual analogue at same calendar week.\n\nMechanism: The value from the same calendar period in the prior year\n(target_end_date - 364 days, i.e., exactly 52 weeks) is used as "}, {"node_id": "n006", "status": "PASS", "mae": 349.74285714285713, "summary": "For 14-day lags (28/35 origins), the most recent observation is a stronger predictor than the prior-year analogue because flu admissions evolve gradually week-to-week during an active season. For lo | Lag-adaptive forecast: persistence for short lags, seasonal naive for long lags.\n\nMechanism:\n  1. Compute lag = (target_end_date - last_observation_date).days.\n  2. If lag <= 21: use the last observ"}, {"node_id": "n014", "status": "PASS", "mae": 333.86994023773514, "summary": "At 14-day lags (28 of 35 origins), the target is two weeks after the last released week. Parent persistence uses only the last level and discards the prior-year seasonal slope between the comparable | Short-lag multiplicative seasonal-ratio forecast.\n\nMechanism:\n  1. Compute lag = (target_end_date - last_observation_date).days.\n  2. If lag <= 21 (short-lag branch):\n     - Let last = admissions at"}, {"node_id": "n030", "status": "PASS", "mae": 278.6842597598869, "summary": "The parent's short-lag branch uses only the last observation's level scaled by a prior-year ratio, discarding the multi-week momentum of the current season. Blending a linear trend extrapolation (fi | Short-lag blend: seasonal ratio + linear trend extrapolation.\n\nMechanism:\n  1. Read history.csv and task.json. Filter to date <= issue_date.\n  2. Compute lag = (target_end_date - last_observation_da"}]
```

# Selected parent result

```json
{"mae": 278.6842597598869, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Short-lag blend: seasonal ratio + linear trend extrapolation.

Mechanism:
  1. Read history.csv and task.json. Filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21 (short-lag branch):
     a) Seasonal-ratio prediction (same as parent):
        - Find p_target: admissions at observation closest to (target_end_date - 364d), tol 7d.
        - Find p_last: admissions at observation closest to (last_date - 364d), tol 7d.
        - If last > 0, p_last > 0, p_target found:
            ratio_pred = last * clip(p_target / p_last, 0.25, 4.0)
          Else ratio_pred = last.
     b) Trend prediction:
        - Take the last min(6, len(history)) rows.
        - Fit a linear regression of admissions on day-offset (days from first of these rows).
        - Extrapolate to the day-offset corresponding to target_end_date.
        - Clip to 0 if negative. If fewer than 3 rows or fit fails, trend_pred = last.
     c) Final prediction = 0.5 * ratio_pred + 0.5 * trend_pred.
  4. If lag > 21 (long-lag branch):
     - Seasonal naive: closest obs to (target_end_date - 364d) within 7d.
     - Fallback: median of all admissions.
  5. Clamp to nonnegative; replace non-finite with 0.
  6. If history is empty: prediction = 0.

Applicability: All 35 rolling origins. The blend captures both the prior-year
seasonal shape and the current multi-week momentum, reducing MAE when the
season is in a clear rising or falling phase.

Deviations: None. Implements planner direction n014-d000 exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_closest(df, target_ts, tol_days=7):
    """Return the admissions value at the row closest to target_ts within tol_days, or None."""
    if df.empty:
        return None
    diff = (df["date"] - target_ts).abs()
    mask = diff <= pd.Timedelta(days=tol_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(df.loc[closest_idx, "admissions"])


def _trend_prediction(df, target_end_date):
    """
    Fit a linear regression on the last min(6, len) rows using day-offset
    from the first of those rows as the predictor. Extrapolate to target_end_date.
    Returns the predicted value (clipped to >= 0) or the last value as fallback.
    """
    n = min(6, len(df))
    if n < 3:
        return float(df["admissions"].iloc[-1])

    recent = df.iloc[-n:].reset_index(drop=True)
    x0 = recent["date"].iloc[0]
    x = (recent["date"] - x0).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    # Target day-offset
    x_target = (target_end_date - x0).days

    # Linear regression: y = a + b*x
    try:
        if np.allclose(y, y[0]):
            # All same value, slope is 0
            return max(0.0, y[0])
        slope, intercept = np.polyfit(x, y, 1)
        pred = intercept + slope * x_target
    except Exception:
        return float(df["admissions"].iloc[-1])

    if not np.isfinite(pred):
        return float(df["admissions"].iloc[-1])

    return max(0.0, pred)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Keep only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: blend seasonal ratio + linear trend
            last = float(history.loc[history["date"].idxmax(), "admissions"])

            # --- Seasonal ratio prediction ---
            p_target_date = target_end_date - pd.Timedelta(days=364)
            p_target = _find_closest(history, p_target_date, tol_days=7)

            p_last_date = last_date - pd.Timedelta(days=364)
            p_last = _find_closest(history, p_last_date, tol_days=7)

            if last > 0 and p_last is not None and p_last > 0 and p_target is not None:
                factor = min(4.0, max(0.25, p_target / p_last))
                ratio_pred = last * factor
            else:
                ratio_pred = last

            # --- Trend prediction ---
            trend_pred = _trend_prediction(history, target_end_date)

            # --- Blend ---
            prediction = 0.5 * ratio_pred + 0.5 * trend_pred
        else:
            # Long-lag branch: seasonal naive
            analogue_date = target_end_date - pd.Timedelta(days=364)
            prediction = _find_closest(history, analogue_date, tol_days=7)
            if prediction is None:
                prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
