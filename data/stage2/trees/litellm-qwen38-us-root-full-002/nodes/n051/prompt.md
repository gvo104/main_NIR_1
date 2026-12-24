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

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "Scaling the 52-week seasonal anchor by the ratio of current-season peak to prior-season peak is more robust than the parent's point-in-time ratio, which is sensitive to the seasonal phase at the latest observation date. During the declining tail of a season, the point-in-time ratio (late-April value / prior-year late-April value) overstates relative intensity because both numerator and denominator are in different phases of their respective curves. Expected to reduce MAE on the 7 long-lag origins by producing a more moderate and stable scaling factor.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv as in parent. Filter to date <= issue_date, finite admissions, sort by date. 2. If empty, prediction = 0.0. 3. Compute latest_date, latest_val, target_lag_days. 4. If target_lag_days <= 105: prediction = latest_val. 5. If target_lag_days > 105: (a) anchor_date = target_end_date - timedelta(weeks=52); find nearest observation within 7 days as seasonal_val. Fallback: median of observations between target_end_date - 56 weeks and target_end_date - 48 weeks. Fallback: latest_val. (b) Define current_season_window: all rows with date in [latest_date - 26*7 days, latest_date]. current_peak = max admissions in this window. (c) Define prior_season_window: all rows with date in [latest_date - 26*7 days - 52*7 days, latest_date - 52*7 days]. prior_peak = max admissions in this window. (d) If prior_season_window is empty or prior_peak <= 0: ratio = 1.0. Else: ratio = current_peak / prior_peak. (e) factor = 1.0 + 0.5 * min(1.0, max(-1.0, ratio - 1.0)). (f) prediction = seasonal_val * factor. 6. Clip to >= 0. If not finite, use latest_val or 0. 7. Write {\"prediction\": value} to ./working/prediction.json.", "rationale": "In the long_lag case, the parent computes ratio = 2337/909 = 2.57 (clamped to 1.0, factor = 1.5), but the recent rows show a clear decline (5911, 5445, 4951, 3957, 2860, 2337 over 5 weeks). The latest observation is in a declining phase, so the point-in-time ratio conflates seasonal phase with true intensity difference. A peak-to-peak ratio would use the full seasonal arc available in the 83-row history.", "title": "Long-lag peak-ratio seasonal scaling", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-03-23", "2023-11-18"], "expected": "Enters long-lag branch (target_lag_days = 203 > 105); 52-week anchor resolves to 3422 (observation on 2023-11-18); current season peak >= 5911 (from 2024-03-23); prediction = 3422 * factor where factor is in [0.5, 1.5] and differs from parent's 1.5 due to peak-based rather than point-in-time ratio."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6616.653741496599. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag linear trend extrapolation with long-lag seasonal scaling.

Mechanism:
- Short-lag (target_lag_days <= 105): Fit OLS y = a + b*x on the last min(6, len)
  rows where x is the 0-indexed week offset from the first row in the window.
  Extrapolate to x = (target_end_date - first_of_window_date).days / 7.
  This captures the strong positive momentum during seasonal onset, which the
  flat latest-observation baseline systematically underestimates.
- Long-lag (target_lag_days > 105): Use the parent's seasonal scaling approach:
  find the 52-week prior value for target_end_date, scale by a damped ratio
  of latest observation to prior-year same-date value.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. If empty, prediction = 0.
4. Compute target_lag_days = (target_end_date - latest_date).days.
5. If target_lag_days <= 105:
   a. Take last min(6, len(df)) rows sorted by date.
   b. Fit OLS y = a + b*x where x is 0-indexed week offset.
   c. Extrapolate to x = (target_end_date - first_of_window_date).days / 7.
   d. prediction = a + b * x_extrap.
   e. Fallback: if fewer than 2 rows, use latest_val.
   f. Clip to >= 0.
6. If target_lag_days > 105:
   a. Compute seasonal_val (52-week anchor).
   b. Compute prior_val at latest_date - 52 weeks.
   c. ratio = latest_val / prior_val (or 1 if unavailable).
   d. factor = 1 + 0.5 * clamp(ratio - 1, -1, 1).
   e. prediction = seasonal_val * factor.
7. Clip to >= 0 and write prediction.json.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import pandas as pd
import numpy as np


def find_value_near_date(df, target_date, max_days=7):
    """Find admissions value at exact date or nearest within max_days."""
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])
    day_diff = (df["date"] - target_date).dt.days.abs()
    candidates = df[day_diff <= max_days]
    if not candidates.empty:
        best_idx = day_diff[candidates.index].idxmin()
        return float(df.loc[best_idx, "admissions"])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        # Latest observation
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"].idxmax(), "admissions"])

        # Compute target lag in days
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 105:
            # Short-lag branch: OLS linear trend extrapolation
            n_window = min(6, len(df))
            window = df.tail(n_window).reset_index(drop=True)

            if len(window) < 2:
                prediction = latest_val
            else:
                # x is 0-indexed week offset from first of these rows
                x = np.arange(len(window), dtype=float)
                y = window["admissions"].values.astype(float)

                # OLS: y = a + b*x
                x_mean = x.mean()
                y_mean = y.mean()
                ss_xx = np.sum((x - x_mean) ** 2)
                ss_xy = np.sum((x - x_mean) * (y - y_mean))

                if ss_xx > 0:
                    b = ss_xy / ss_xx
                    a = y_mean - b * x_mean
                else:
                    a = y_mean
                    b = 0.0

                # Extrapolate to target
                first_of_window_date = window["date"].iloc[0]
                x_extrap = (target_end_date - first_of_window_date).days / 7.0

                prediction = a + b * x_extrap

            # Clip to nonnegative
            prediction = max(0.0, float(prediction))
        else:
            # Long-lag branch: seasonal scaling (from parent)
            anchor_date = target_end_date - timedelta(weeks=52)
            seasonal_val = find_value_near_date(df, anchor_date, max_days=7)

            if seasonal_val is None:
                lower = target_end_date - timedelta(weeks=56)
                upper = target_end_date - timedelta(weeks=48)
                win = df[(df["date"] >= lower) & (df["date"] <= upper)]
                if not win.empty:
                    seasonal_val = float(win["admissions"].median())
                else:
                    seasonal_val = latest_val

            prior_date = latest_date - timedelta(weeks=52)
            prior_val = find_value_near_date(df, prior_date, max_days=7)

            if prior_val is not None and np.isfinite(prior_val) and prior_val > 0:
                ratio = latest_val / prior_val
            else:
                ratio = 1.0

            factor = 1.0 + 0.5 * min(1.0, max(-1.0, ratio - 1.0))
            prediction = seasonal_val * factor

            prediction = max(0.0, float(prediction))

    # Ensure finite
    if not np.isfinite(prediction):
        if not df.empty:
            prediction = float(df.loc[df["date"].idxmax(), "admissions"])
        else:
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
