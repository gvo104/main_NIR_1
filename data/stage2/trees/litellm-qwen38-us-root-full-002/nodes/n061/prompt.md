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

sample_id: n061. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d001", "hypothesis": "Averaging the current observation level (last_y) with the prior-year anchor directly captures both the current season's intensity and the seasonal timing, without the indirect and noisy ratio mechanism. This should outperform both pure naive (which ignores seasonality) and the parent's ratio blend (which introduces clipping bias) for long-lag origins.", "implementation_instructions": "Read history.csv and task.json. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 21: prediction = last_y. If gap_days > 21: compute anchor_date = target_end_date - 52 weeks. Use lookup_value(df, anchor_date) (exact, nearest within 7 days, median of +/-4 week window). If anchor is None or <= 0, fall back to last_y. Otherwise prediction = 0.5 * last_y + 0.5 * anchor. Clamp to >= 0. Write to ./working/prediction.json. Required inputs: history.csv, task.json. No learned components. Deterministic O(n).", "rationale": "The parent's ratio mechanism (last_y / base at last_date - 52 weeks) is an indirect proxy for seasonal adjustment that can be clipped and amplifies noise in sparse spring data. A direct 50/50 average of the two most relevant level estimates is more robust and avoids the multiplicative distortion. In the long_lag case, this gives 0.5*2337 + 0.5*3422 = 2879.5, between naive (2337) and seasonal naive (3422).", "title": "Direct level blend long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Prediction equals 2879.5, computed as 0.5 * 2337 (last observation at 2024-04-27) + 0.5 * 3422 (anchor at 2023-11-18)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6428.557142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Bounded long-lag severity blend around prior-year target for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21): use naive prediction (last observed value).
- For long-lag origins (gap > 21): compute a prior-year anchor at target - 52 weeks
  (exact match, nearest within 7 days, or median of the 48-56 week window). Then compute
  a current/prior severity ratio by dividing the last observed value by the observation
  at last_date - 52 weeks (same lookup logic). The ratio is clipped to [0.5, 2.0] to
  prevent overforecast from sparse spring data. The final prediction is
  0.5 * anchor + 0.5 * anchor * ratio, blending the prior-year target with the
  current-season intensity signal.
- If gap <= 0: prediction is the last observed value.
- Fallbacks: if anchor is missing/<=0, use last_y; if base is missing/<=0, use anchor.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def lookup_value(df, target_date):
    """Look up a value near target_date: exact, nearest within 7 days, median of +/-4 weeks."""
    # Exact match
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - target_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target_date - 4 weeks and target_date + 4 weeks
    lower = target_date - timedelta(weeks=4)
    upper = target_date + timedelta(weeks=4)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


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
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        if gap_days <= 0:
            prediction = last_y
        elif gap_days <= 21:
            # Short-lag: naive
            prediction = last_y
        else:
            # Long-lag: bounded severity blend
            # Anchor: value near target - 52 weeks
            anchor_date = target - timedelta(weeks=52)
            anchor = lookup_value(df, anchor_date)

            if anchor is None or anchor <= 0:
                prediction = last_y
            else:
                # Base: value near last_date - 52 weeks
                base_date = last_date - timedelta(weeks=52)
                base = lookup_value(df, base_date)

                if base is None or base <= 0:
                    prediction = anchor
                else:
                    r = last_y / base
                    if not np.isfinite(r) or r <= 0:
                        prediction = anchor
                    else:
                        r = float(np.clip(r, 0.5, 2.0))
                        prediction = 0.5 * anchor + 0.5 * anchor * r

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
