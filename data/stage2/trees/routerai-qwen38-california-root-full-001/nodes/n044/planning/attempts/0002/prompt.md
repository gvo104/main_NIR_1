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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 541.1142857142858, "summary": "Primary signal is the short-term slope from the last three observations. Expected effect: adds a small positive momentum adjustment for short_lag when the recent path is upward. Plausible for short_ | Recent 3-week OLS trend for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 and n >= 3: fit OLS on last 3 observations (x=0,1,2),\n  forecast at x = 2 + lag_da"}, {"node_id": "n009", "status": "PASS", "mae": 782.2585857849309, "summary": "The raw prior-year same-week value assumes the current season has the same overall intensity as the prior year. Scaling it by the ratio of current overall median to prior-year overall median account | Level-adjusted seasonal index for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days > 28 (long-lag / seasonal gap):\n  1. Compute prior_target_date = target_end_date -"}, {"node_id": "n021", "status": "PASS", "mae": 784.85, "summary": "For the 7 origins with target lag >160 days, the prior-year same-week anchor is useful, but the parent's all-history median ratio mixes unrelated seasons and can produce unstable long-lag forecasts. | Conservative contemporaneous seasonal index for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 (short-lag):\n  Use the mean of the last min(4, n) observations"}, {"node_id": "n044", "status": "PASS", "mae": 509.24285714285713, "summary": "Twenty-eight of 35 validation origins are 14-day short-lag, so the short-lag branch dominates MAE. The parent's last-4 mean discards phase-specific seasonal acceleration. Adding a shrunken prior-yea | Short-lag prior-year 14-day seasonal delta for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 (short-lag):\n  1. Set last to the last finite nonnegative admis"}]
```

# Selected parent result

```json
{"mae": 509.24285714285713, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Short-lag prior-year 14-day seasonal delta for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag):
  1. Set last to the last finite nonnegative admission; if unavailable, use median of last up to 3 finite nonnegative values, else 0.
  2. Compute prior_target_date = target_end_date - 364 days, prior_base_date = target_end_date - 378 days.
  3. Find closest observation to each date within 7 days.
  4. If either match is missing, nonfinite, or <= 0, prediction = last.
  5. Otherwise seasonal_add = 0.25 * (prior_target_value - prior_base_value), clipped to [-100, 100].
  6. prediction = last + seasonal_add, clamped to finite nonnegative.

- If lag_days > 28 (long-lag / seasonal gap):
  Conservative contemporaneous seasonal index (unchanged from parent).

Control trace (target_end_date=2024-11-23, last_obs=2024-11-09, lag_days=14):
- last = 142
- prior_target_date = 2023-11-23, closest obs within 7d = 2023-11-25 (459)
- prior_base_date = 2023-11-09, closest obs within 7d = 2023-11-11 (231)
- seasonal_add = 0.25 * (459 - 231) = 57, within [-100, 100]
- prediction = 142 + 57 = 199.0
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=7):
    """Find the closest observation to target_date within max_days.
    Returns the value (float) if found and > 0, else None."""
    target_ts = pd.Timestamp(target_date)
    date_diffs = (df["date"] - target_ts).abs()
    idx = date_diffs.idxmin()
    min_diff_days = int(date_diffs.loc[idx].days)
    if min_diff_days <= max_days:
        val = df["admissions"].iloc[idx]
        if np.isfinite(val) and val > 0:
            return float(val)
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: prior-year 14-day seasonal delta
            # Set last to the last finite nonnegative admission
            last_val = df["admissions"].iloc[-1]
            if np.isfinite(last_val) and last_val >= 0:
                last = float(last_val)
            else:
                # Fallback: median of last up to 3 finite nonnegative values
                recent = df["admissions"].iloc[-3:]
                valid = recent[np.isfinite(recent.values) & (recent.values >= 0)]
                if len(valid) > 0:
                    last = float(valid.median())
                else:
                    last = 0.0

            # Compute prior dates
            prior_target_date = target_end_date - timedelta(days=364)
            prior_base_date = target_end_date - timedelta(days=378)

            # Find closest observations within 7 days
            pt_val = find_closest_obs(df, prior_target_date, max_days=7)
            pb_val = find_closest_obs(df, prior_base_date, max_days=7)

            if pt_val is None or pb_val is None:
                prediction = last
            else:
                seasonal_add = 0.25 * (pt_val - pb_val)
                seasonal_add = max(-100.0, min(100.0, seasonal_add))
                prediction = last + seasonal_add

            # Clamp to finite nonnegative
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
            prediction = max(0.0, float(prediction))

        else:
            # Long-lag branch: conservative contemporaneous seasonal index (unchanged from parent)
            prior_target_date = target_end_date - timedelta(days=364)
            target_ts = pd.Timestamp(prior_target_date)
            date_diffs = (df["date"] - target_ts).abs()
            idx = date_diffs.idxmin()
            min_diff_days = int(date_diffs.loc[idx].days)

            if min_diff_days <= 21:
                py_target_val = float(df["admissions"].iloc[idx])
            else:
                py_target_val = None

            if py_target_val is None or py_target_val <= 0:
                overall_median = float(df["admissions"].median())
                if np.isfinite(overall_median) and overall_median > 0:
                    prediction = overall_median
                else:
                    last_val = float(df["admissions"].iloc[-1])
                    if np.isfinite(last_val) and last_val >= 0:
                        prediction = last_val
                    else:
                        prediction = 0.0
            else:
                k = min(4, n)
                current_window = df.iloc[-k:]
                current_dates = current_window["date"].values
                current_vals = current_window["admissions"].values

                prior_mask = pd.Series(False, index=df.index)
                for cd in current_dates:
                    cd_ts = pd.Timestamp(cd)
                    prior_date = cd_ts - pd.Timedelta(days=364)
                    lo = prior_date - pd.Timedelta(days=21)
                    hi = prior_date + pd.Timedelta(days=21)
                    mask = (df["date"] >= lo) & (df["date"] <= hi)
                    prior_mask = prior_mask | mask

                prior_window = df.loc[prior_mask, "admissions"]

                cur_median = float(np.median(current_vals))
                prior_median = (
                    float(prior_window.median()) if len(prior_window) > 0 else 0.0
                )

                if (
                    len(current_window) >= 4
                    and len(prior_window) >= 4
                    and prior_median > 0
                    and cur_median > 0
                ):
                    raw = cur_median / prior_median
                    adj = 1.0 + 0.25 * (raw - 1.0)
                    adj = max(0.75, min(1.25, adj))
                    prediction = py_target_val * adj
                else:
                    prediction = py_target_val

            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
            prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
