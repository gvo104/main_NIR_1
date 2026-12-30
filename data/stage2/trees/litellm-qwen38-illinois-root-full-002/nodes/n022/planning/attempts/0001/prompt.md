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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 450.6, "summary": "The value at the same calendar position one year prior is the best predictor when no recent data exists (long lag) and a reasonable baseline for short lag. Expected effect: captures seasonal timing  | Annual Analogue (Seasonal Naive) forecast for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Compute target_end_date minus 365 days.\n  - Find the observation in history closest to th"}, {"node_id": "n004", "status": "PASS", "mae": 265.0857142857143, "summary": "The parent applies seasonal naive to all origins, but for 14-day lag origins the last observed value is a much better predictor than a year-ago value because the current level differs from last year | Lag-adaptive hybrid forecast for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Compute target_lag_days = (target_end_date - last_observation_date).days.\n  - If target_lag_days <= 28"}, {"node_id": "n010", "status": "PASS", "mae": 244.81428571428572, "summary": "When the last observation is 14 days before target, the current level is rising or falling with the seasonal curve. Adding a small momentum term (0.3× the 2-week change) captures this drift, reducin | Momentum-adjusted persistence for short-lag origins with seasonal-naive fallback.\n\nMechanism:\n  - Compute target_lag_days = (target_end_date - last_observation_date).days.\n  - If target_lag_days <= "}, {"node_id": "n022", "status": "PASS", "mae": 267.3012394795503, "summary": "The prior-year two-week growth ratio contains seasonal acceleration information that the parent's short-lag branch discards. Applying half of that ratio to the current level should improve 14-day-la | Damped seasonal-ratio short-lag forecast with seasonal-naive long-lag fallback.\n\nMechanism:\n  - Compute target_lag_days = (target_end_date - last_observation_date).days.\n  - If target_lag_days <= 28"}]
```

# Selected parent result

```json
{"mae": 267.3012394795503, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Damped seasonal-ratio short-lag forecast with seasonal-naive long-lag fallback.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28 and n_rows >= 2:
      Compute the prior-year two-week growth ratio:
        base   = closest observation to (last_obs_date - 365 days) within ±14 days
        anchor = closest observation to (target_end_date - 365 days) within ±14 days
      If both exist and base > 0:
        ratio = anchor / base, clipped to [0.5, 2.0]
        prediction = last_value * (1 + 0.5 * (ratio - 1))
      Else (base missing/zero or anchor missing):
        Fall back to parent short rule: last_value + 0.3 * (last_value - prev_value)
  - If target_lag_days <= 28 and n_rows < 2:
      prediction = last_value (pure persistence).
  - If target_lag_days > 28:
      Seasonal naive: find observation closest to target_end_date - 365 days
      within ±14 days. Fallback to mean of 3 nearest, then month-median.
  - If history is empty: prediction = 0.

Rationale:
  The prior-year growth ratio captures seasonal acceleration (e.g., influenza
  ramp-up) that a simple momentum term misses. Applying half the ratio's
  deviation from 1.0 damps the adjustment, limiting overcorrection when the
  current season is weaker or stronger than last year.

Applicability:
  - Short-lag origins (lag <= 28 days): seasonal-ratio adjustment leverages
    year-over-year seasonal shape.
  - Long-lag origins (lag > 28 days): seasonal naive leverages annual periodicity.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df_dates, df_values, target_date, max_days=14):
    """Find the value at the date closest to target_date within max_days.
    Returns None if no date is within max_days."""
    diffs = (df_dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=max_days):
        return float(df_values[idx])
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch
            last_value = float(df["admissions"].iloc[-1])

            if n_rows >= 2:
                # Try seasonal-ratio adjustment
                base_target = last_obs_date - pd.Timedelta(days=365)
                anchor_target = target_end_date - pd.Timedelta(days=365)

                base_val = find_closest(
                    df["date"], df["admissions"], base_target, max_days=14
                )
                anchor_val = find_closest(
                    df["date"], df["admissions"], anchor_target, max_days=14
                )

                if base_val is not None and anchor_val is not None and base_val > 0:
                    ratio = anchor_val / base_val
                    ratio = np.clip(ratio, 0.5, 2.0)
                    prediction = last_value * (1.0 + 0.5 * (ratio - 1.0))
                else:
                    # Fallback: parent momentum rule
                    prev_value = float(df["admissions"].iloc[-2])
                    prediction = last_value + 0.3 * (last_value - prev_value)
            else:
                # Only 1 row: pure persistence
                prediction = last_value
        else:
            # Long-lag: seasonal naive
            if n_rows < 53:
                # Fallback: median of observations in same calendar month ±1
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                # Main mechanism: annual analogue
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)

                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
