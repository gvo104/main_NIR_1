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

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "The parent computes a single ratio r = last_y / base from one week pair. This is sensitive to weekly noise (e.g., a single anomalous week). Using the median of ratios over the last 3-4 weeks where both current and prior-year values exist produces a more stable estimate of the year-over-year level shift, reducing variance in the seasonal component and improving MAE especially when individual weeks have reporting anomalies.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. Compute gap_days. 2. For gap_days <= 21 (short-lag): (a) Compute anchor = prev_value(df, target - 52w) as in parent. (b) Compute the median ratio: for each of the last min(4, len(df)) rows with date d_i and value y_i, compute base_i = prev_value(df, d_i - 52w). If base_i is not None and base_i > 0, record ratio_i = y_i / base_i. If at least 2 valid ratios exist, median_r = median(ratios). If only 1 valid ratio, median_r = that ratio. If 0 valid ratios, fall back to last_y (naive). Clip median_r to [0.5, 2.0]. (c) seasonal = anchor * median_r. (d) prediction = 0.5 * last_y + 0.5 * seasonal. 3. For gap_days > 21: use parent's compute_seasonal_anchor unchanged. 4. Fallbacks: if anchor is None or <= 0, prediction = last_y. If df empty, prediction = 0. Clip to >= 0, replace non-finite with 0.", "rationale": "In the short_lag case, the single ratio is 2516/2776 ≈ 0.906. If the prior year had a mild week at 2023-11-11 (2776) but the current year is tracking consistently at ~90% of prior year across multiple weeks, the median of 3-4 such ratios would be more representative than any single pair. The calendar_rows confirm 2023-11-11=2776 and 2023-11-25=4387 are available for ratio computation.", "title": "Median multi-week year-over-year ratio for seasonal component", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11"], "expected": "At least 2 valid YoY ratios are computed from the last 3-4 weeks (e.g., 2516/2776≈0.91 and ratios for prior weeks); the median of these ratios is used in the seasonal component rather than a single-week ratio"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4931.429381484751. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Bounded short-lag prior-year ratio blended with naive for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21): Compute a seasonal anchor at target-52 weeks
  and a base at last_date-52 weeks using the prev() helper (exact, nearest within 7 days,
  median within ±4 weeks, or None). The ratio r = last_y / base is clipped to [0.5, 2.0].
  The seasonal prediction is anchor * r. The final prediction is a 50/50 blend of the
  last observed value (naive) and the seasonal prediction. This carries seasonal level
  information while limiting overshoot when the season is flat.
- For long-lag origins (gap > 21): Use the parent seasonal anchor (exact target-52 weeks,
  nearest 7 days, median 48-56 weeks, last_y, 0).
- If gap <= 0: prediction = last_y.
- If any component is missing or non-finite: fall back to last_y.

The prev(d) helper finds the observation at date d: exact match, nearest within 7 days,
median of dates within d±4 weeks, or None.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def prev_value(df, d):
    """Find the admissions value at date d using hierarchical fallback."""
    # Exact match
    exact = df[df["date"] == d]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - d).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of dates within d-4 weeks to d+4 weeks
    lower = d - timedelta(weeks=4)
    upper = d + timedelta(weeks=4)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor for long-lag: value near target - 52 weeks."""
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
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        if gap_days <= 0:
            prediction = last_y
        elif gap_days <= 21:
            # Short-lag branch: prior-year ratio blended with naive
            anchor_date = target - timedelta(weeks=52)
            base_date = last_date - timedelta(weeks=52)

            anchor = prev_value(df, anchor_date)
            base = prev_value(df, base_date)

            if anchor is None or anchor <= 0 or base is None or base <= 0:
                prediction = last_y
            else:
                r = last_y / base
                if not np.isfinite(r) or r <= 0:
                    prediction = last_y
                else:
                    r = float(np.clip(r, 0.5, 2.0))
                    seasonal = anchor * r
                    prediction = 0.5 * last_y + 0.5 * seasonal
        else:
            # Long-lag branch: parent seasonal anchor
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, float(prediction))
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
