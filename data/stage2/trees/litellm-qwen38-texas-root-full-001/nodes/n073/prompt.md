# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n073. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d001", "hypothesis": "For short-lag origins, the current season's relative intensity (recent level vs. prior-year same period) provides a scaling factor that adjusts the prior-year target to reflect whether this season is stronger or weaker than last year. This should reduce MAE on the 28 short-lag origins by avoiding both the over-prediction of a raw analogue (when this season is weaker) and the noise amplification of a pure trend.", "implementation_instructions": "Read task.json and history.csv. Filter to date <= issue_date. Compute gap = (target_end_date - last_obs_date).days. If gap <= 21 (short-lag): (1) v_last = admissions at last_obs_date. (2) d_pl = last_obs_date - 364 days; find v_prior_last within 14-day tolerance. (3) d_pt = target_end_date - 364 days; find v_prior_target within 14-day tolerance. (4) If v_prior_last > 0 and v_prior_target is not None: prediction = (v_last / v_prior_last) * v_prior_target. (5) Else fall back to 52-week analogue (v_prior_target if available, else mean of last 4). If gap > 21 (long-lag): use 52-week analogue directly (d0 = target_end_date - 364, 14-day tolerance, fallback mean of last 4). Fallback for zero denominator: if v_prior_last == 0, use v_prior_target as prediction. Clamp to 0 if negative.", "rationale": "In the short_lag case, recent admissions (182 on 2024-11-09) are far below the prior-year same-period value (427 on 2023-11-11), indicating a weaker season. The raw 52-week analogue (534) would over-predict, while a 3-week trend would under-predict. A ratio of 182/427 * 534 ≈ 228 captures both the seasonal shape and the current season's level.", "title": "Seasonal Ratio Scaling for Short-Lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "v_last=182, v_prior_last=427, v_prior_target=534; prediction = (182/427)*534 ≈ 227.6"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 634.1809523809525. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-lag 3-week linear trend for weekly Texas influenza hospital admissions.

Mechanism: When the gap between the last observation and the target date is
small (0 to 21 days), we fit a linear trend through the last 3 (or fewer)
observations and extrapolate to the target date. This captures within-season
acceleration or decline that a fixed prior-year analogue would discard.

If the gap exceeds 21 days (or is negative), we fall back to the 52-week
seasonal analogue: find the history row closest to target_end_date - 364 days
within 14 days. If no such row exists, use the mean of the last 4 observations.

Applicability: The trend branch is most useful during active flu seasons when
admissions are changing rapidly week-over-week. The analogue branch handles
longer lags where the last observation is too stale for a meaningful trend.

Material deviation: None. Implements the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_analogue_value(df, target_date, tolerance_days=14):
    """Find the admissions value at target_date or nearest within tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= tolerance_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        d_last = df["date"].iloc[-1]
        gap_days = (target_end_date - d_last.to_pydatetime()).days

        if 0 <= gap_days <= 21:
            # Trend branch: last 3 rows or fewer
            n = min(3, len(df))
            recent = df.tail(n).reset_index(drop=True)

            if n == 1:
                prediction = float(recent["admissions"].iloc[0])
            else:
                # Fit y = alpha + beta * ((date - first_date).days / 7)
                first_date = recent["date"].iloc[0]
                x = ((recent["date"] - first_date).dt.days / 7.0).values.astype(float)
                y = recent["admissions"].values.astype(float)

                x_mean = x.mean()
                y_mean = y.mean()
                sxx = float(np.sum((x - x_mean) ** 2))

                if sxx == 0.0 or not math.isfinite(sxx):
                    prediction = float(recent["admissions"].iloc[-1])
                else:
                    sxy = float(np.sum((x - x_mean) * (y - y_mean)))
                    beta = sxy / sxx
                    alpha = y_mean - beta * x_mean

                    x_target = (target_end_date - first_date.to_pydatetime()).days / 7.0
                    prediction = alpha + beta * x_target

                    if not math.isfinite(prediction):
                        prediction = float(recent["admissions"].iloc[-1])

            # Replace negative values by 0
            if prediction < 0:
                prediction = 0.0
        else:
            # Analogue branch: 52-week seasonal analogue
            d0 = pd.Timestamp(target_end_date - timedelta(days=364))
            v1 = find_analogue_value(df, d0, tolerance_days=14)

            if v1 is not None:
                prediction = v1
            else:
                last_n = min(4, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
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
