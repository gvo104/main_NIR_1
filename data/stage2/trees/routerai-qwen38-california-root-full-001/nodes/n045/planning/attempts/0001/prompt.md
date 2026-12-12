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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 541.1142857142858, "summary": "Primary signal is the short-term slope from the last three observations. Expected effect: adds a small positive momentum adjustment for short_lag when the recent path is upward. Plausible for short_ | Recent 3-week OLS trend for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 and n >= 3: fit OLS on last 3 observations (x=0,1,2),\n  forecast at x = 2 + lag_da"}, {"node_id": "n009", "status": "PASS", "mae": 782.2585857849309, "summary": "The raw prior-year same-week value assumes the current season has the same overall intensity as the prior year. Scaling it by the ratio of current overall median to prior-year overall median account | Level-adjusted seasonal index for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days > 28 (long-lag / seasonal gap):\n  1. Compute prior_target_date = target_end_date -"}, {"node_id": "n021", "status": "PASS", "mae": 784.85, "summary": "For the 7 origins with target lag >160 days, the prior-year same-week anchor is useful, but the parent's all-history median ratio mixes unrelated seasons and can produce unstable long-lag forecasts. | Conservative contemporaneous seasonal index for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 (short-lag):\n  Use the mean of the last min(4, n) observations"}, {"node_id": "n045", "status": "PASS", "mae": 781.0071428571429, "summary": "The seven gap origins with 160-203 day lead times need a stable seasonal anchor. The parent's ratio scaling can be unstable when the prior-year contemporaneous base is near zero. Suppressing the sca | Long-lag low-base guard for prior-year anchor.\n\nMechanism:\n- If lag_days <= 28 (short-lag):\n  Use the mean of the last min(4, n) observations, with fallback to last obs then 0.\n\n- If lag_days > 28 ("}]
```

# Selected parent result

```json
{"mae": 781.0071428571429, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Long-lag low-base guard for prior-year anchor.

Mechanism:
- If lag_days <= 28 (short-lag):
  Use the mean of the last min(4, n) observations, with fallback to last obs then 0.

- If lag_days > 28 (long-lag / seasonal gap):
  1. prior_target_date = target_end_date - 364 days.
  2. Find closest history date within 21 days -> py_target_value.
  3. If py_target_value is missing, nonfinite, or <= 0, fallback to overall
     finite positive median, else last finite nonnegative value, else 0.
  4. current_ref = median of last min(4, n) observations.
  5. prior_ref_date = last_obs_date - 364 days.
  6. Find closest history date within 7 days of prior_ref_date -> prior_ref_value.
  7. If prior_ref_value is missing, nonfinite, <= 0, or < 30,
     or if current_ref is nonfinite or <= 0: prediction = py_target_value.
  8. Otherwise: raw = current_ref / prior_ref_value,
     adj = 1 + 0.25 * (raw - 1), clip adj to [0.75, 1.25],
     prediction = py_target_value * adj.
  9. Clamp to finite nonnegative.

Key difference from parent: The parent used a union window (all obs within 21 days of
each current_window_date - 364d) requiring >= 4 observations. This version uses a single
prior_ref_date (last_obs_date - 364d) with a 7-day search window, and adds a low-base guard:
if prior_ref_value < 30, scaling is suppressed entirely. This avoids unstable ratios when
the prior-year reference is near zero (e.g., 26 in the control case).

Control trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
- prior_target_date = 2023-11-18, closest obs = 360 -> py_target_value = 360
- current_ref = median([150, 178, 154, 151]) = 152.5
- prior_ref_date = 2023-04-29, closest obs = 26 -> prior_ref_value = 26
- prior_ref_value = 26 < 30 -> guard triggers, prediction = 360.0
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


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
            # Short-lag: mean of last min(4, n) observations
            k = min(4, n)
            prediction = float(df["admissions"].iloc[-k:].mean())
            if not np.isfinite(prediction) or prediction < 0:
                prediction = float(df["admissions"].iloc[-1])
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = 0.0
        else:
            # Long-lag branch: prior-year anchor with low-base guard
            # Step 1-2: Find py_target_value
            prior_target_date = target_end_date - timedelta(days=364)
            target_ts = pd.Timestamp(prior_target_date)
            date_diffs = (df["date"] - target_ts).abs()
            idx = date_diffs.idxmin()
            min_diff_days = int(date_diffs.loc[idx].days)

            if min_diff_days <= 21:
                py_target_value = float(df["admissions"].iloc[idx])
            else:
                py_target_value = None

            # Step 3: Fallback if py_target_value is missing/nonfinite/<=0
            if (
                py_target_value is None
                or not np.isfinite(py_target_value)
                or py_target_value <= 0
            ):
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
                # Step 4: current_ref = median of last min(4, n) observations
                k = min(4, n)
                current_ref = float(np.median(df["admissions"].iloc[-k:]))

                # Step 5-6: prior_ref_date = last_obs_date - 364d, find closest within 7 days
                prior_ref_date = last_obs_date - timedelta(days=364)
                prior_ref_ts = pd.Timestamp(prior_ref_date)
                date_diffs2 = (df["date"] - prior_ref_ts).abs()
                idx2 = date_diffs2.idxmin()
                min_diff_days2 = int(date_diffs2.loc[idx2].days)

                if min_diff_days2 <= 7:
                    prior_ref_value = float(df["admissions"].iloc[idx2])
                else:
                    prior_ref_value = None

                # Step 7: Guard conditions
                if (
                    prior_ref_value is None
                    or not np.isfinite(prior_ref_value)
                    or prior_ref_value <= 0
                    or prior_ref_value < 30
                    or not np.isfinite(current_ref)
                    or current_ref <= 0
                ):
                    prediction = py_target_value
                else:
                    # Step 8: Compute ratio and adjustment
                    raw = current_ref / prior_ref_value
                    adj = 1.0 + 0.25 * (raw - 1.0)
                    adj = max(0.75, min(1.25, adj))
                    prediction = py_target_value * adj

                # Step 9: Clamp to finite nonnegative
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = 0.0
                prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
