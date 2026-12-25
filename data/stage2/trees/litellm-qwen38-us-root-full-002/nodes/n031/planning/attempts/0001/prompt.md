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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 9213.828571428572, "summary": "The value on the same calendar Saturday one year before the target approximates the seasonal level. Most useful for long-lag origins where no recent data exists near the target, and provides a seaso | Annual analogue: same Saturday 52 weeks prior.\n\nMechanism: Compute analogue_date = target_end_date - 364 days (exactly 52 weeks,\npreserving day-of-week). Find the row in history.csv whose date equal"}, {"node_id": "n006", "status": "PASS", "mae": 6423.668027210882, "summary": "For short-lag origins (28 of 35), the last observation is only 14 days before the target, so a linear trend extrapolation on the most recent 6 weeks captures the current trajectory far better than a | Recent trend extrapolation with seasonal fallback.\n\nMechanism:\n- Compute lag = (target_end_date - last_observed_date).days.\n- If lag <= 28 (short-lag origin): fit OLS linear regression on the last u"}, {"node_id": "n014", "status": "PASS", "mae": 5415.927020408163, "summary": "The parent's full OLS extrapolation overshoots on some short-lag origins, making it worse than persistence (6423.67 vs 6332.71 MAE). Damping the trend adjustment to 40% of the full extrapolation kee | Damped trend blend for short-lag origins with seasonal fallback for long-lag.\n\nMechanism:\n- Compute lag = (target_end_date - last_observed_date).days.\n- If lag <= 28 (short-lag origin):\n  1. Select "}, {"node_id": "n031", "status": "PASS", "mae": 7337.743183673471, "summary": "The recent 6-week trajectory shows positive acceleration (convex shape). A quadratic OLS fit captures this curvature and produces a higher prediction than the linear damped trend during the rising p | Quadratic trend for short-lag origins with seasonal fallback for long-lag.\n\nMechanism:\n- Compute lag = (target_end_date - last_observed_date).days.\n- If lag <= 28 (short-lag origin):\n  1. Select las"}]
```

# Selected parent result

```json
{"mae": 7337.743183673471, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Quadratic trend for short-lag origins with seasonal fallback for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Select last min(6, len(df)) rows.
  2. If fewer than 4 rows, fall back to parent's damped trend.
  3. Compute x = day-offsets from first selected row, y = admissions.
  4. Fit quadratic: np.polyfit(x, y, 2) -> [a, b, c].
  5. Compute x_target = (target_end_date - first_selected_date).days.
  6. If a > 0 (convex/accelerating): prediction = a*x_target^2 + b*x_target + c, clip at 0.
  7. If a <= 0 (concave or linear): fall back to parent's damped trend
     (0.4 * OLS_slope * gap_days + last_value, clipped at 0).
  8. If prediction not finite, fall back to parent's damped trend.
- If lag > 28 (long-lag origin): annual analogue fallback chain
  (exact match, +/-7 days, same-month+/-1 prev year median, last-52 median).
- Fallback: if no rows at all, prediction = 0.

Rationale: During the rising phase of flu season, the recent trajectory often
shows positive acceleration (convex shape). A quadratic OLS fit captures this
curvature and produces a higher prediction than the linear damped trend. When
the quadratic coefficient is non-positive (deceleration or linear), we fall
back to the damped linear trend to avoid over-extrapolation.
"""

import json
import os
import numpy as np
import pandas as pd


def damped_trend_fallback(recent, last_observed_date, target_end_date):
    """Parent's damped linear trend: last_value + 0.4 * slope * gap_days."""
    n = len(recent)
    if n < 3:
        return float(recent.iloc[-1]["admissions"])

    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    last_value = float(recent.iloc[-1]["admissions"])
    gap_days = float((target_end_date - last_observed_date).days)
    prediction = last_value + 0.4 * slope * gap_days
    return max(0.0, prediction)


def long_lag_prediction(df, target_end_date):
    """Annual analogue fallback chain for long-lag origins."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within +/-7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of same month +/-1 month in previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        lag = (target_end_date - last_observed_date).days

        if lag <= 28:
            # Short-lag: quadratic trend with damped fallback
            n = min(6, len(df))
            if n < 4:
                # Not enough rows for quadratic; use parent's damped trend
                prediction = damped_trend_fallback(
                    df, last_observed_date, target_end_date
                )
            else:
                recent = df.tail(n).reset_index(drop=True)
                first_date = recent.iloc[0]["date"]
                x = (recent["date"] - first_date).dt.days.values.astype(float)
                y = recent["admissions"].values.astype(float)

                # Fit quadratic: y = a*x^2 + b*x + c
                coeffs = np.polyfit(x, y, 2)
                a, b, c = coeffs[0], coeffs[1], coeffs[2]

                x_target = float((target_end_date - first_date).days)

                if a > 0:
                    # Convex/accelerating: use quadratic extrapolation
                    prediction = a * x_target**2 + b * x_target + c
                    prediction = max(0.0, prediction)
                    if not np.isfinite(prediction):
                        prediction = damped_trend_fallback(
                            recent, last_observed_date, target_end_date
                        )
                else:
                    # Concave or linear: fall back to damped trend
                    prediction = damped_trend_fallback(
                        recent, last_observed_date, target_end_date
                    )
        else:
            # Long-lag: annual analogue with fallback chain
            prediction = long_lag_prediction(df, target_end_date)

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
