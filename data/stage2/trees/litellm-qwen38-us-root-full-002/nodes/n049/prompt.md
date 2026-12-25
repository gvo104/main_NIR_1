# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n049. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d001", "hypothesis": "The parent's peak-based season-strength ratio (max in 26-week windows) is noisy and mixed seasonal phases, which degraded performance (n023 MAE 5766 vs n010 MAE 5380). A direct comparison of the 52-week anchor to the 104-week anchor compares the same calendar point across consecutive seasons, isolating pure severity change without phase contamination.", "implementation_instructions": "1. Compute target_lag_days as in the parent.\n2. If target_lag_days > 21 (long-lag branch):\n   a. Compute anchor_52 exactly as the parent does (exact date at target_end_date - 52w, nearest within 7 days, median in 48-56w window, else latest_val).\n   b. Compute anchor_104: find observation at target_end_date - 104 weeks. Use exact date match, else nearest within 7 days, else median in [target_end_date - 108w, target_end_date - 100w], else None.\n   c. If anchor_104 is not None and anchor_104 > 0:\n      - ratio = anchor_52 / anchor_104\n      - adj = 1.0 + 0.2 * (ratio - 1.0), capped to [0.7, 1.5]\n      - prediction = anchor_52 * adj\n   d. Else (anchor_104 unavailable or zero): prediction = anchor_52 (raw anchor, no scaling).\n   e. Cap prediction to [0, inf). If not finite, use latest_val.\n3. Short-lag branch (target_lag_days <= 21): unchanged from parent.\nRequired inputs: history.csv, task.json. Fallback: if history has fewer than 105 rows, anchor_104 will likely be unavailable; use raw anchor_52.", "rationale": "In the long_lag fixed input, the 52-week anchor is 2023-11-18 (value 3422). The parent's recent_season_window [2023-11-04, 2024-04-27] captures the 2023-24 peak (5911 on 2024-03-23), while prior_season_window [2023-05-07, 2023-11-04] captures the tail of 2022-23. This peak-to-peak comparison conflates phase differences with severity. A 52/104-week anchor ratio directly compares the same November point in consecutive years.", "title": "Direct 52/104-week anchor ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-13"], "expected": "Method finds anchor_52 at 2023-11-18 (value 3422 from calendar_rows). It attempts to find anchor_104 near 2022-11-19 (should exist given 83 rows from 2022-10-01). Prediction should be in [2400, 5100] (i.e., 3422 * [0.7, 1.5]), using the raw anchor if 104-week data is unavailable."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5766.158367346939. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Season-strength ratio scaling for long-lag anchor in weekly US influenza hospital admissions forecasting.

Mechanism:
- Short-lag branch (target_lag_days <= 21): Damped linear trend extrapolation from recent observations.
- Long-lag branch (target_lag_days > 21): 52-week seasonal anchor scaled by a damped ratio of
  consecutive season peaks to account for season-to-season severity shifts.

Long-lag branch details:
1. Compute 52-week anchor (exact date match, nearest within 7 days, median in 48-56 week window, else latest_val).
2. Define recent_season_window = [latest_date - 26 weeks, latest_date] and
   prior_season_window = [latest_date - 52 weeks, latest_date - 26 weeks].
3. recent_peak = max(admissions) in recent_season_window; prior_peak = max(admissions) in prior_season_window.
4. If both peaks exist and prior_peak > 0: ratio = recent_peak / prior_peak;
   adj = 1 + 0.3 * (ratio - 1); cap adj to [0.5, 2.0].
5. prediction = anchor * adj.
6. Fallback: if either peak window is empty or prior_peak == 0, use raw anchor (no scaling).

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"] == latest_date, "admissions"].iloc[0])
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 21:
            # Short-lag damped trend branch
            m = min(6, max(3, len(df)))
            m = min(m, len(df))
            recent = df.tail(m).reset_index(drop=True)

            if len(recent) < 2:
                prediction = latest_val
            else:
                x = ((recent["date"] - latest_date).dt.days / 7.0).values
                y = recent["admissions"].values.astype(float)

                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = ((x - x_mean) ** 2).sum()
                Sxy = ((x - x_mean) * (y - y_mean)).sum()

                if Sxx == 0:
                    prediction = latest_val
                else:
                    slope = Sxy / Sxx
                    prediction = latest_val + 0.5 * slope * (target_lag_days / 7.0)
                    if not np.isfinite(prediction):
                        prediction = latest_val
        else:
            # Long-lag seasonal branch with season-strength ratio scaling
            # Step 1: Compute 52-week anchor
            anchor_date = target_end_date - timedelta(weeks=52)

            exact = df[df["date"] == anchor_date]
            if not exact.empty:
                anchor = float(exact.iloc[0]["admissions"])
            else:
                day_diff = (df["date"] - anchor_date).dt.days.abs()
                candidates = df[day_diff <= 7]
                if not candidates.empty:
                    best_idx = day_diff[candidates.index].idxmin()
                    anchor = float(df.loc[best_idx, "admissions"])
                else:
                    lower = target_end_date - timedelta(weeks=56)
                    upper = target_end_date - timedelta(weeks=48)
                    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                    if not window.empty:
                        anchor = float(window["admissions"].median())
                    else:
                        anchor = latest_val

            # Step 2-5: Season-strength ratio scaling
            recent_season_start = latest_date - timedelta(weeks=26)
            prior_season_start = latest_date - timedelta(weeks=52)
            prior_season_end = latest_date - timedelta(weeks=26)

            recent_window = df[
                (df["date"] >= recent_season_start) & (df["date"] <= latest_date)
            ]
            prior_window = df[
                (df["date"] >= prior_season_start) & (df["date"] <= prior_season_end)
            ]

            if not recent_window.empty and not prior_window.empty:
                recent_peak = float(recent_window["admissions"].max())
                prior_peak = float(prior_window["admissions"].max())

                if prior_peak > 0:
                    ratio = recent_peak / prior_peak
                    adj = 1.0 + 0.3 * (ratio - 1.0)
                    adj = max(0.5, min(2.0, adj))
                    prediction = anchor * adj
                else:
                    prediction = anchor
            else:
                prediction = anchor

            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0

    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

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
