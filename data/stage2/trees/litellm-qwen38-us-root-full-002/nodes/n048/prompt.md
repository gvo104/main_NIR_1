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

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "When target_lag_days <= 21, the ratio of recent observations to their 52-week-prior counterparts captures current-season intensity relative to last year. Applying this ratio to last year's target-week value projects along the curvilinear seasonal path, which outperforms linear trend extrapolation during onset, peak, and decline phases where the trajectory is non-linear.", "implementation_instructions": "1. Compute target_lag_days = (target_end_date - latest_date).days as in the parent.\n2. If target_lag_days <= 21 (short-lag branch):\n   a. Find anchor_52: the observation at target_end_date - 52 weeks. Use exact date match, else nearest within 7 days, else median in [target_end_date - 56w, target_end_date - 48w], else fall through to step e.\n   b. For each of the last 4 observations in df, find its 52-week-prior observation (exact date match, else nearest within 7 days). Collect pairs (this_val, last_val) where last_val > 0.\n   c. If at least 2 valid pairs exist: ratio = median(this_val / last_val for all pairs). prediction = anchor_52 * ratio.\n   d. If fewer than 2 valid pairs OR anchor_52 could not be found: fall back to the parent's damped linear trend (last 6 points, slope * 0.5 * lag_weeks + latest_val).\n   e. Cap prediction to [0, inf). If not finite, use latest_val.\n3. Long-lag branch (target_lag_days > 21): unchanged from parent.\nRequired inputs: history.csv, task.json. Fallback: if history has fewer than 53 rows, skip ratio computation and use damped trend directly.", "rationale": "In the short_lag fixed input, recent observations show rapid seasonal rise (287 on 2024-10-05 to 2516 on 2024-11-09), while last year's same period went from 2776 (2023-11-11) to 4387 (2023-11-25). The ratio 2516/2776 ~ 0.91 indicates this season is slightly weaker at this phase. Projecting 4387 * 0.91 ~ 3992 follows the seasonal shape, whereas the parent's damped linear trend extrapolates to ~2950, likely under-predicting during the steep onset phase.", "title": "Ratio-based seasonal shape projection for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Method finds anchor_52 at 2023-11-25 (value 4387) and computes at least one ratio pair (2024-11-09 val 2516 / 2023-11-11 val 2776 ~ 0.91). Prediction should be in [3500, 4500], reflecting 4387 scaled by a ratio near 0.9."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
