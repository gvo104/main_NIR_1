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

sample_id: n028. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d000", "hypothesis": "For 14-day origins, the prior-year target week scaled by the current/prior ratio at the last observed week carries seasonal level. Blending 50% with the last observation should reduce naive underprediction during rise and limit trend-like overshoot when the season is flat.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date. If empty write 0. Let target=target_end_date, last_date=last date, last_y=last admissions, gap=(target-last_date).days; if gap<=0 pred=last_y. Helper prev(d): exact d, else nearest within 7 days, else median of dates within d-4 weeks to d+4 weeks, else None. If 0<gap<=21: anchor=prev(target-52 weeks); base=prev(last_date-52 weeks). If anchor missing/<=0 or base missing/<=0, pred=last_y. Else r=last_y/base; if r nonfinite/<=0, pred=last_y; else r=clip(r,0.5,2.0), seasonal=anchor*r, pred=0.5*last_y+0.5*seasonal. If gap>21 use the parent seasonal anchor (exact target-52 weeks, nearest 7 days, median 48-56 weeks, last_y, 0). Final prediction=max(0, finite), write JSON.", "rationale": "The parent ignores the seasonal anchor for short lags and uses naive unless the last three values are strictly increasing; n001 naive also had lower MAE than the trend ancestors. Fixed short_lag has 2024-11-09=2516, 2023-11-11=2776, and 2023-11-25=4387, giving a usable ratio of 0.906.", "title": "Bounded short-lag prior-year ratio blended with naive", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "short-lag blend branch: anchor=4387 at 2023-11-25, base=2776 at 2023-11-11, clipped ratio=2516/2776≈0.906, prediction≈0.5*2516+0.5*4387*0.906≈3246."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6866.622857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Monotonicity-gated damped trend with naive fallback for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21), a monotonicity gate is applied first:
  the last 3 admissions values (v1, v2, v3 oldest to newest) must be strictly
  increasing (v1 < v2 < v3). If the gate passes, a damped linear trend is computed
  from the last up to 4 recent rows (within 35 days of the last observation). The
  trend slope is the median of per-week slopes between consecutive pairs. The
  forecast is last_value + 0.8 * slope * (gap_days / 7). If the gate fails, the
  prediction falls back to the last observed value (naive), avoiding overprediction
  during peak/decline seasons where values are high but not strictly increasing.
- For long-lag origins (gap > 21) or when fewer than 3 rows exist, use a seasonal
  anchor: the observation at target - 52 weeks (exact match, nearest within 7 days,
  or median of the 48-56 week window), falling back to the last observed value or 0.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor: value near target - 52 weeks."""
    anchor_date = target - timedelta(weeks=52)

    # Exact match
    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target - 56 weeks and target - 48 weeks
    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    # Last value
    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        # Compute seasonal anchor as fallback
        seasonal_anchor = compute_seasonal_anchor(df, target)

        # Last observation
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        prediction = None

        # Short-lag branch with monotonicity gate
        if 0 < gap_days <= 21:
            if len(df) < 3:
                # Fewer than 3 rows: use naive
                prediction = last_y
            else:
                # Gate: check if last 3 values are strictly increasing
                v1 = float(df.iloc[-3]["admissions"])
                v2 = float(df.iloc[-2]["admissions"])
                v3 = float(df.iloc[-1]["admissions"])

                if v1 < v2 < v3:
                    # Gate passes: compute damped trend
                    cutoff = last_date - timedelta(days=35)
                    recent = df[df["date"] >= cutoff]

                    if len(recent) >= 3:
                        recent_tail = recent.tail(4).reset_index(drop=True)

                        slopes = []
                        for i in range(1, len(recent_tail)):
                            delta_days = (
                                recent_tail.loc[i, "date"]
                                - recent_tail.loc[i - 1, "date"]
                            ).days
                            if delta_days > 0:
                                y_curr = float(recent_tail.loc[i, "admissions"])
                                y_prev = float(recent_tail.loc[i - 1, "admissions"])
                                slope_i = (y_curr - y_prev) / (delta_days / 7.0)
                                slopes.append(slope_i)

                        if slopes:
                            s = float(np.median(slopes))
                            if s > 0 and np.isfinite(s):
                                p = last_y + 0.8 * s * (gap_days / 7.0)
                                if np.isfinite(p) and p >= 0:
                                    prediction = p

                # Gate fails or trend not computed: use naive
                if prediction is None:
                    prediction = last_y

        # Long-lag or fallback to seasonal anchor
        if prediction is None:
            prediction = seasonal_anchor

        prediction = max(0.0, prediction)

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
