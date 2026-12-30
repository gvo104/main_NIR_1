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

sample_id: n073. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d001", "hypothesis": "HW with estimated initialization can overfit to recent volatility (e.g., the spike to 347 in the short_lag case). Blending 70% HW with 30% seasonal naive (last year's same week) stabilizes the forecast by anchoring it to the actual seasonal level observed a year ago, reducing variance on the 28 short-lag origins.", "implementation_instructions": "In the short-lag branch (gap <= 60 days, n_obs >= 104): (1) Fit HW as in the parent (additive trend, additive seasonal, period 52, estimated init) and obtain hw_forecast. (2) Compute seasonal_naive: find the observation closest to (target_end_date - 364 days) within 14 days; if found, use its value; if not, use the median of all admissions. (3) Set prediction = 0.7 * hw_forecast + 0.3 * seasonal_naive. (4) If HW fails (exception or non-finite), fall back to seasonal_ratio_fallback as in the parent. (5) Clamp to max(0, prediction). Keep the long-lag branch as repaired in Direction 1. Required inputs: history.csv, task.json. Fallback for missing seasonal naive: use median of all admissions. Fallback for HW failure: use seasonal_ratio_fallback (last_value × ratio of last-year target week to last-year current week).", "rationale": "In the short_lag fixed input, the last 6 weeks show high volatility (53, 17, 135, 113, 101, 347). The seasonal naive value (closest to 2023-11-23 is 2023-11-25 with value 701) provides a stable anchor for the expected November peak. A 0.7/0.3 blend retains HW's trend and level tracking while tempering its sensitivity to single-week spikes, which should reduce MAE on origins where the last observation is an outlier.", "title": "Blend HW with seasonal naive for short-lag robustness", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2024-11-02"], "expected": "The forecast equals 0.7 * hw_forecast + 0.3 * 701, where 701 is the seasonal naive value from 2023-11-25 (closest to target_end_date 2024-11-23 minus 364 days = 2023-11-23, within 14 days). The result should be strictly less than hw_forecast alone and strictly greater than 0.3 * 701 = 210.3."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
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
