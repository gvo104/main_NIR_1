# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "The sqrt-damped year-to-year ratio over-adjusts the long-lag forecast because the reference week (last_date - 364) sits in a different flu-season phase than the target week, inflating the ratio. Reverting to the raw annual analogue value should restore the n016-level performance on the 7 long-lag origins (gaps 161-203 days) and reduce overall MAE.", "implementation_instructions": "In the long-lag branch (gap > 60 days): (1) Compute analogue_target = target_end_date - 364 days. (2) Use find_closest with max_diff_days=14 to locate the analogue observation. (3) If found, set prediction = value at that observation (raw annual analogue, no scaling). (4) If not found, set prediction = median of all admissions. (5) Clamp to max(0, prediction). Remove the ref_idx lookup and the sqrt-ratio computation entirely. Keep the short-lag branch (HW with seasonal-ratio fallback) unchanged. Required inputs: history.csv, task.json. Fallback: if no analogue within 14 days, use median of all admissions; if history has fewer than 52 rows, use median.", "rationale": "The parent regressed from 369.87 (n016) to 399.18 (n035) after introducing the sqrt-damped ratio in the long-lag branch. For the long_lag fixed input, the ratio is 266/137 ≈ 1.94, damped to 1.39, producing a prediction of ~907 vs. the raw analogue of 652. The 7 long-lag origins contribute 7/35 of total MAE, so a ~250-point reduction on those origins would lower overall MAE by ~50 points.", "title": "Raw annual analogue for long-lag (revert sqrt-damping)", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Prediction equals 652.0 (the raw value at 2023-11-18, the annual analogue of target_end_date 2024-11-16), with no year-to-year ratio applied. The value at 2023-04-29 (137) is NOT used in the computation."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 399.1843206066638. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Year-to-year scaled annual analogue for long-lag Florida influenza
hospital admissions forecasting.

Mechanism:
- If gap <= 60 days AND we have >= 104 observations (2 full seasonal cycles):
  - Fit statsmodels ExponentialSmoothing with trend='add', seasonal='add',
    seasonal_periods=52, initialization_method='estimated'.
  - Compute h = max(1, round(gap / 7)) as the number of weekly steps ahead.
  - Call fitted.forecast(h) and take the last element.
  - Fallback to seasonal ratio logic if HW fails.
- If gap > 60 days (long-lag branch, the key modification):
  a. Find analogue_idx: closest observation to (target_end_date - 364 days)
     within 14 days.
  b. Find ref_idx: closest observation to (last_date - 364 days) within 14 days.
  c. If both found and value at ref_idx > 0:
     - ratio = last_value / value_at_ref_idx
     - damped_ratio = ratio ** 0.5
     - prediction = value_at_analogue_idx * damped_ratio
  d. Else: prediction = value_at_analogue_idx (raw annual analogue).
  e. If analogue_idx not found: prediction = median of all admissions.
- Clamp: prediction = max(0.0, prediction).

Applicability: For long-lag origins (gap > 60 days), the raw annual analogue
ignores the current season's relative intensity. Scaling the analogue by the
square root of the year-to-year ratio at the last observed week partially
accounts for a stronger or weaker current season. The square root provides
a damped adjustment that avoids overreacting to a single observation.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest(df, target_date, max_diff_days=14):
    """Find the row index in df whose date is closest to target_date within max_diff_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_diff_days:
        return idx
    return None


def seasonal_ratio_fallback(df, last_date, last_value, target_end_date):
    """Seasonal ratio logic for short-lag origins (parent's fallback)."""
    row_a_target = last_date - pd.Timedelta(days=364)
    row_b_target = target_end_date - pd.Timedelta(days=364)

    idx_a = find_closest(df, row_a_target, max_diff_days=14)
    idx_b = find_closest(df, row_b_target, max_diff_days=14)

    if idx_a is not None and idx_b is not None:
        row_a_value = float(df.iloc[idx_a]["admissions"])
        row_b_value = float(df.iloc[idx_b]["admissions"])
        if row_a_value > 0:
            ratio = row_b_value / row_a_value
            return last_value * ratio
        else:
            return last_value
    else:
        return last_value


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])
    n_obs = len(df)

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: try Holt-Winters first
        prediction = None

        if n_obs >= 104:
            try:
                h = max(1, int(round(gap / 7)))
                series = df["admissions"].values.astype(float)

                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                fcst_array = fitted.forecast(h)

                prediction = float(fcst_array[-1])

                if not np.isfinite(prediction):
                    prediction = None
            except Exception:
                prediction = None

        # Fallback to seasonal ratio if HW didn't produce a valid result
        if prediction is None:
            prediction = seasonal_ratio_fallback(
                df, last_date, last_value, target_end_date
            )
    else:
        # Long lag: year-to-year scaled annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        analogue_idx = find_closest(df, analogue_target, max_diff_days=14)

        if analogue_idx is None:
            # Step e: fallback to median
            prediction = float(np.median(df["admissions"].values))
        else:
            value_at_analogue = float(df.iloc[analogue_idx]["admissions"])

            # Step b: find ref_idx (closest to last_date - 364 days)
            ref_target = last_date - pd.Timedelta(days=364)
            ref_idx = find_closest(df, ref_target, max_diff_days=14)

            if ref_idx is not None:
                value_at_ref = float(df.iloc[ref_idx]["admissions"])
                if value_at_ref > 0:
                    # Step c: scaled analogue
                    ratio = last_value / value_at_ref
                    damped_ratio = ratio**0.5
                    prediction = value_at_analogue * damped_ratio
                else:
                    # Step d: raw annual analogue
                    prediction = value_at_analogue
            else:
                # Step d: raw annual analogue
                prediction = value_at_analogue

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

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
