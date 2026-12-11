# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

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

# Independent sample

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "Replacing the single last observation with an exponentially weighted average of the last 4 observations reduces sensitivity to single-week noise while preserving recency emphasis. Expected effect: lower MAE on short-lag origins where the final observation is an outlier relative to the recent trajectory, without sacrificing responsiveness to genuine level shifts.", "implementation_instructions": "For lag_days <= 28 (short-lag): 1) Take the last min(4, n) observations. If n >= 4, apply weights [0.1, 0.2, 0.3, 0.4] (oldest to newest) to compute base. If n < 4, use equal weights on available observations. If all values are non-finite or negative, base = 0. 2) Compute prior_target_date = target_end_date - 364 days, prior_base_date = target_end_date - 378 days. 3) Find closest observation to each date within 7 days. 4) If either is missing, nonfinite, or <= 0, prediction = base. 5) Otherwise seasonal_add = 0.25 * (prior_target_val - prior_base_val), clipped to [-100, 100]. 6) prediction = base + seasonal_add, clamped to finite nonnegative. For lag_days > 28: keep the parent's long-lag branch unchanged. Required inputs: history.csv, task.json. Fallback: if n == 0, prediction = 0.0.", "rationale": "The parent uses last=142 as the base, but the preceding week was 89 (a 60% drop) and the one before was 130. The last observation may reflect a transient spike. A recency-weighted average (weights 0.1, 0.2, 0.3, 0.4 for obs[-4] through obs[-1]) gives base ≈ 116.5, which is more representative of the recent level. Adding the same seasonal delta (57) yields ≈ 173.5, a more conservative and potentially more accurate forecast.", "title": "Recency-weighted base with prior-year delta", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-11-02", "2024-11-09"], "expected": "base = 0.1*70 + 0.2*130 + 0.3*89 + 0.4*142 = 116.5; prediction = 116.5 + 57 = 173.5, within range [150, 195]"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 509.24285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
