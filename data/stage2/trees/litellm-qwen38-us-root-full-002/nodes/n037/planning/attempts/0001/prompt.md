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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 9213.828571428572, "summary": "The value on the same calendar Saturday one year before the target approximates the seasonal level. Most useful for long-lag origins where no recent data exists near the target, and provides a seaso | Annual analogue: same Saturday 52 weeks prior.\n\nMechanism: Compute analogue_date = target_end_date - 364 days (exactly 52 weeks,\npreserving day-of-week). Find the row in history.csv whose date equal"}, {"node_id": "n007", "status": "PASS", "mae": 4946.142151755334, "summary": "The annual analogue captures seasonal timing but assumes the current season has the same amplitude as last year. Scaling the analogue by the ratio of this year's value to last year's value at a comp | Seasonal ratio (YoY amplitude scaling): Annual analogue scaled by recent YoY ratio.\n\nMechanism:\n1. Compute analogue_date = target_end_date - 364 days (52 weeks, same day-of-week).\n   Find the analog"}, {"node_id": "n017", "status": "PASS", "mae": 5176.006437469619, "summary": "For the 7 origins with lag 161-203, there is no recent target-season data and a single 52-week analogue can be noisy; weighting the same calendar-week value across the prior 2-3 years, with the near | Long-lag multi-year seasonal anchor: Weighted combination of prior-year seasonal values.\n\nMechanism:\n1. Compute lag_days = (target_end_date - last_observed_date).days\n2. If lag_days <= 28 (short-lag"}, {"node_id": "n037", "status": "PASS", "mae": 5269.209168252822, "summary": "The parent uses only the last observed value in the YoY ratio, discarding the recent trend. When admissions are in a strong upswing (or downswing), the last observation underestimates (or overestima | Trend-extrapolated seasonal ratio for one-week-ahead influenza hospital admission forecasting.\n\nMechanism:\n1. Compute lag_days = (target_end_date - last_observed_date).days\n2. If lag_days <= 28 (sho"}]
```

# Selected parent result

```json
{"mae": 5269.209168252822, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Trend-extrapolated seasonal ratio for one-week-ahead influenza hospital admission forecasting.

Mechanism:
1. Compute lag_days = (target_end_date - last_observed_date).days
2. If lag_days <= 28 (short-lag branch):
   - Compute analogue_value using the fallback chain (exact match at target-364d, ±7d,
     same-month median of prior year, last-52 median).
   - Find prior-year counterpart of last observation (last_date - 364d, exact or ±7d).
   - Take the last min(6, n) observations and fit OLS linear regression of admissions
     on week-index (0-based from the first of these observations).
   - Extrapolate to the week-index corresponding to target_end_date:
     x_target = (target_end_date - first_trend_date).days / 7.
   - If extrapolated value is negative, clamp to 0.
   - prediction = analogue_value * (trend_projected / prior_year_value).
   - Fallback: if fewer than 3 observations available for trend, use last_obs_value directly.
   - If prior_year_value is not found or is 0, use analogue_value.
3. If lag_days > 28 (long-lag branch):
   - For k=1,2,3: anchor_date = target_end_date - 364*k days
   - Find admission value at anchor_date (exact or within 7 days).
   - For each found finite nonnegative value, assign weight 0.6^(k-1).
   - If total weight > 0: prediction = sum(w*v) / sum(w)
   - Otherwise: fall back to the analogue_value chain.
4. Clamp to [0, inf), ensure finite.

Applicability: The trend extrapolation is most beneficial when admissions are in a
strong upswing or downswing (e.g., early flu season ramp-up), where the last observed
value underestimates (or overestimates) the true target-week level.

Deviation: None from the planner direction. The OLS is computed manually (slope and
intercept via standard formulas) to avoid unnecessary dependency overhead.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of rows in same calendar month ±1 month of previous year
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


def fit_trend_extrapolate(df, target_end_date, max_window=6):
    """
    Fit OLS linear regression on last min(max_window, n) observations
    and extrapolate to target_end_date.
    Returns the extrapolated value (clamped to >= 0).
    If fewer than 3 observations, returns None.
    """
    n = len(df)
    window = min(max_window, n)
    if window < 3:
        return None

    recent = df.tail(window).reset_index(drop=True)
    dates = recent["date"].values
    values = recent["admissions"].values.astype(float)

    first_trend_date = pd.Timestamp(dates[0])
    target_ts = pd.Timestamp(target_end_date)

    # Week indices: 0-based from first observation
    x = np.array([(pd.Timestamp(d) - first_trend_date).days / 7.0 for d in dates])
    y = values

    # OLS: y = a + b*x
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y - y_mean))

    if Sxx < 1e-12:
        # All x values identical (shouldn't happen with weekly data)
        return float(y[-1])

    b = Sxy / Sxx
    a = y_mean - b * x_mean

    # Extrapolate to target date
    x_target = (target_ts - first_trend_date).days / 7.0
    predicted = a + b * x_target

    if predicted < 0:
        predicted = 0.0

    return float(predicted)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short-lag branch: trend-extrapolated seasonal ratio
        analogue_value = find_analogue_value(df, target_end_date)

        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        last_obs_value = float(df["admissions"].iloc[-1])

        # Try trend extrapolation
        trend_projected = fit_trend_extrapolate(df, target_end_date, max_window=6)

        if trend_projected is not None:
            current_level = trend_projected
        else:
            # Fallback: fewer than 3 observations, use last_obs_value
            current_level = last_obs_value

        if prior_year_value is not None and prior_year_value > 0:
            ratio = current_level / prior_year_value
            prediction = analogue_value * ratio
        else:
            prediction = analogue_value
    else:
        # Long-lag branch: multi-year seasonal anchor (unchanged from parent)
        total_weight = 0.0
        weighted_sum = 0.0

        for k in range(1, 4):
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)
            value = find_value_near_date(df, anchor_date, tolerance_days=7)

            if value is not None and math.isfinite(value) and value >= 0:
                w = 0.6 ** (k - 1)
                total_weight += w
                weighted_sum += w * value

        if total_weight > 0:
            prediction = weighted_sum / total_weight
        else:
            # Fallback to analogue chain
            prediction = find_analogue_value(df, target_end_date)

    # Ensure nonnegative and finite
    prediction = float(prediction)
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 4946.142151755334, "node_id": "n007"}, {"mae": 5176.006437469619, "node_id": "n017"}, {"mae": 5269.209168252822, "node_id": "n037"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
