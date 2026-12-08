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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 7181.128, "summary": "The seasonal shape (relative weekly pattern within the year) is stable across years, but the overall level varies. By estimating seasonal indices from all available data and multiplying by an indepe | Multiplicative Seasonal Index with Level Estimation for weekly US influenza\nhospital admissions forecasting.\n\nMechanism:\n  1. Compute seasonal indices via ratio-to-centered-moving-average, grouped\n "}, {"node_id": "n009", "status": "PASS", "mae": 9213.828571428572, "summary": "A Holt-Winters model with multiplicative seasonality (period=52) and additive trend, fitted on all available history, will outperform both the parent's ratio-to-MA seasonal indices and the simple 52 | Holt-Winters Multiplicative Exponential Smoothing for weekly US influenza\nhospital admissions forecasting.\n\nMechanism:\n  1. Read history.csv and task.json. Parse dates and admissions.\n  2. Compute s"}, {"node_id": "n020", "status": "PASS", "mae": 4848.384, "summary": "For the 28 origins with a 14-day observation-to-target lag, the latest admission level and the prior-year week-over-week change are more reliable than global Holt-Winters parameters. Forecast = last | Short-lag seasonal ratio anchor for weekly US influenza hospital admissions.\n\nMechanism:\n  1. Read task.json and history.csv. Filter to rows with finite admissions\n     and date <= min(issue_date, t"}, {"node_id": "n043", "status": "PASS", "mae": 4327.065714285714, "summary": "Blending the parent's seasonal ratio forecast (weight 0.7) with a damped one-step momentum extrapolation (weight 0.3) captures the acceleration visible in the last 2-3 weeks that the single ratio pa | Damped momentum blend with seasonal ratio for weekly US influenza hospital admissions.\n\nMechanism:\n  1. Read task.json and history.csv. Filter to rows with finite admissions\n     and date <= min(iss"}]
```

# Selected parent result

```json
{"mae": 4327.065714285714, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Damped momentum blend with seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv. Filter to rows with finite admissions
     and date <= min(issue_date, target_end_date). Sort by date.
  2. If no valid rows, write 0.0.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. Helper nearest_value(d): find the observation closest in calendar date
     to d, returning its value only if within 14 days, else None.
  5. If lag_days <= 28 (short-lag branch):
     a. Seasonal component:
        - tp = nearest_value(target_end_date - 364 days)  [prior-year target week]
        - rp = nearest_value(last_date - 364 days)         [prior-year reference week]
        - If both found, rp > 0, and last_val is finite:
          scale = clip(last_val / rp, 0.25, 4.0)
          seasonal_pred = tp * scale
        - Else: seasonal_pred = tp if tp is not None else last_val
     b. Momentum component:
        - If n >= 2 and prev_val > 0:
          growth = last_val / prev_val
          damped_growth = 0.5 * (growth - 1.0)
          weeks_ahead = lag_days / 7.0
          momentum_pred = last_val * (1.0 + damped_growth) ** weeks_ahead
        - Else: momentum_pred = last_val
     c. pred = 0.7 * seasonal_pred + 0.3 * momentum_pred
  6. If lag_days > 28 (long-lag branch):
     - pred = nearest_value(target_end_date - 364 days) if found else last_val
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale: In the short-lag case, the last few weeks may show strong acceleration
(e.g., week-over-week ratios of 1.35 then 1.75). The parent's seasonal ratio
applied to the prior-year target week may under-predict if the current season
continues to outpace last year's trajectory. A damped momentum term (damping 0.5
on the most recent growth rate) adds a modest upward correction. The 0.7 weight
on the seasonal component guards against over-extrapolation on declining origins.

Fallback: If any intermediate value in the short-lag blend is non-finite, use
seasonal_pred alone; if seasonal_pred is also non-finite, use last_val.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap_days=14):
    """Find the value closest in calendar date to target_date.
    Returns the value if within max_gap_days, else None."""
    if len(dates) == 0:
        return None

    dt_array = np.array(dates, dtype="datetime64[ns]")
    target = np.datetime64(target_date)

    idx = np.searchsorted(dt_array, target)

    # Examine neighbors: idx-1 and idx
    candidates = []
    if idx > 0:
        candidates.append(idx - 1)
    if idx < len(dt_array):
        candidates.append(idx)

    if not candidates:
        return None

    # Find the candidate with minimum absolute gap
    best_idx = min(candidates, key=lambda i: abs(dt_array[i] - target))

    gap_days = abs(dt_array[best_idx] - target) / np.timedelta64(1, "D")

    if gap_days <= max_gap_days:
        return values[best_idx]
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    # Upper bound for filtering: observations published by issue_date
    upper_bound = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[df["admissions"].notna()]
    df = df[df["date"] <= upper_bound]
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].astype(float).tolist()
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]
    lag_days = (target_end_date - last_date).days

    prediction = None

    if lag_days <= 28:
        # Short-lag branch: blend seasonal ratio with damped momentum
        target_prior = target_end_date - pd.Timedelta(days=364)
        ref_prior = last_date - pd.Timedelta(days=364)

        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        rp = nearest_value(dates, values, ref_prior, max_gap_days=14)

        # Seasonal component
        if tp is not None and rp is not None and rp > 0 and np.isfinite(last_val):
            scale = last_val / rp
            scale = float(np.clip(scale, 0.25, 4.0))
            seasonal_pred = tp * scale
        else:
            seasonal_pred = tp if tp is not None else last_val

        # Momentum component
        if n >= 2 and values[-2] > 0 and np.isfinite(values[-2]):
            prev_val = values[-2]
            growth = last_val / prev_val
            damped_growth = 0.5 * (growth - 1.0)
            weeks_ahead = lag_days / 7.0
            momentum_pred = last_val * (1.0 + damped_growth) ** weeks_ahead
        else:
            momentum_pred = last_val

        # Blend
        if np.isfinite(seasonal_pred) and np.isfinite(momentum_pred):
            prediction = 0.7 * seasonal_pred + 0.3 * momentum_pred
        elif np.isfinite(seasonal_pred):
            prediction = seasonal_pred
        else:
            prediction = last_val

    else:
        # Long-lag branch: seasonal naive (prior-year same week)
        target_prior = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        prediction = tp if tp is not None else last_val

    # Final validation and clamping
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        if np.isfinite(last_val) and last_val >= 0:
            prediction = last_val
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(prediction, 2)}, f)


if __name__ == "__main__":
    main()
```
