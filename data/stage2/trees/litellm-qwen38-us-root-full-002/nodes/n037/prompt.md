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

sample_id: n037. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "The parent uses only the last observed value in the YoY ratio, discarding the recent trend. When admissions are in a strong upswing (or downswing), the last observation underestimates (or overestimates) the target-week level. Extrapolating a linear trend to the target date provides a better 'current level' estimate for the ratio.", "implementation_instructions": "In the short-lag branch (lag_days <= 28), replace last_obs_value with a trend-extrapolated value: (1) Take the last min(6, n) observations. (2) Fit OLS linear regression of admissions on week-index (0-based from the first of these). (3) Extrapolate to the week-index corresponding to target_end_date (i.e., (target_end_date - first_trend_date).days / 7). (4) If the extrapolated value is negative, clamp to 0. (5) Use this extrapolated value as the numerator in the ratio: prediction = analogue_value * (trend_projected / prior_year_value). (6) Fallback: if fewer than 3 observations available, use last_obs_value directly. (7) If prior_year_value is not found or is 0, use analogue_value. Required inputs: history.csv, task.json. The long-lag branch remains unchanged from the parent (multi-year weighted).", "rationale": "In the short_lag case, the last 6 observations (287, 261, 548, 1070, 1440, 2516) show a steep accelerating upward trend. The last value 2516 likely underestimates the 2024-11-23 target, so the ratio 2516/2776=0.906 under-scales the analogue 4387, yielding 3975 which is probably too low.", "title": "Trend-extrapolated seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-11-09", "2023-11-25"], "expected": "Linear trend through recent observations (548 at 2024-10-19, 2516 at 2024-11-09) extrapolated to 2024-11-23 yields a value exceeding 2516, so prediction = 4387 * (trend_val/2776) > 4387*(2516/2776) ≈ 3975."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5176.006437469619. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag multi-year seasonal anchor: Weighted combination of prior-year seasonal values.

Mechanism:
1. Compute lag_days = (target_end_date - last_observed_date).days
2. If lag_days <= 28 (short-lag branch):
   - Compute analogue_value using the fallback chain (exact match at target-364d, ±7d,
     same-month median of prior year, last-52 median).
   - Find prior-year counterpart of last observation (last_date - 364d, exact or ±7d).
   - If found and > 0, prediction = analogue_value * (last_obs / prior_year_value).
   - Otherwise, prediction = analogue_value.
3. If lag_days > 28 (long-lag branch):
   - For k=1,2,3: anchor_date = target_end_date - 364*k days
   - Find admission value at anchor_date (exact or within 7 days).
   - For each found finite nonnegative value, assign weight 0.6^(k-1).
   - If total weight > 0: prediction = sum(w*v) / sum(w)
   - Otherwise: fall back to the parent analogue_value chain.
4. Clamp to [0, inf), ensure finite.

Applicability: The long-lag branch is most beneficial for origins where the last
observation is 161-203 days before the target (i.e., no recent target-season data).
In these cases, a single 52-week analogue can be noisy; weighting multiple prior-year
anchors with the nearest year dominant reduces variance when the nearest season is
atypical.

Deviation: None from the planner direction.
"""

import json
import os
import math
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of rows in same calendar month ±1 month of previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short-lag branch: preserve parent logic
        analogue_value = find_analogue_value(df, target_end_date)

        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        last_obs_value = float(df["admissions"].iloc[-1])

        if prior_year_value is not None and prior_year_value > 0:
            ratio = last_obs_value / prior_year_value
            prediction = analogue_value * ratio
        else:
            prediction = analogue_value
    else:
        # Long-lag branch: multi-year seasonal anchor
        total_weight = 0.0
        weighted_sum = 0.0

        for k in range(1, 4):
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)
            value = find_value_near_date(df, anchor_date, tolerance_days=7)

            if value is not None and math.isfinite(value) and value >= 0:
                w = 0.6 ** (k - 1)
                total_weight += w
                weighted_sum += w * value

        if total_weight > 0:
            prediction = weighted_sum / total_weight
        else:
            # Fallback to parent analogue chain
            prediction = find_analogue_value(df, target_end_date)

    # Ensure nonnegative and finite
    prediction = float(prediction)
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
