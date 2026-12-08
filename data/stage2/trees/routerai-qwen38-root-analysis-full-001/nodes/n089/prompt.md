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

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "Using the geometric mean of the last 2–3 week-over-week growth rates instead of only the most recent ratio produces a more stable momentum estimate. A single-week spike or dip (e.g., 1440→2516 giving growth 1.75) overstates the sustainable trend; smoothing over 2–3 weeks reduces variance in the momentum component and should lower MAE on origins where the most recent week is an outlier relative to the broader short-term trend.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter and sort identically.\n2. Compute lag_days. If lag_days <= 28 (short-lag):\n   a. Seasonal component: identical to parent (nearest_value for tp and rp, scale clipped [0.25, 4.0], seasonal_pred = tp * scale).\n   b. Momentum component (modified):\n      - Determine window: use the last min(3, n-1) week-over-week ratios. That is, if n>=4 use ratios r1=v[-1]/v[-2], r2=v[-2]/v[-3], r3=v[-3]/v[-4]; if n==3 use r1, r2; if n==2 use r1 only.\n      - Filter to ratios where the denominator > 0 and both values are finite.\n      - If no valid ratios: momentum_pred = last_val.\n      - Otherwise: geo_mean = exp(mean(log(valid_ratios))). damped_growth = 0.5 * (geo_mean - 1.0). weeks_ahead = lag_days / 7.0. momentum_pred = last_val * (1.0 + damped_growth) ** weeks_ahead.\n   c. Blend: pred = 0.7 * seasonal_pred + 0.3 * momentum_pred (same weights as parent).\n3. If lag_days > 28: use parent's long-lag logic (prior-year same week).\n4. Clamp to >= 0, ensure finite, write round(pred, 2).\n\nFallback: If fewer than 1 valid ratio exists, fall back to single-week momentum (parent behavior). If seasonal_pred is non-finite, use momentum_pred alone. If both non-finite, use last_val.", "rationale": "In the short_lag fixed input, the last two week-over-week ratios are 1440/1070=1.346 and 2516/1440=1.747. The parent uses only the most recent ratio (1.747), giving damped_growth=0.374 and momentum_pred≈4757. The geometric mean of both ratios is (1.346×1.747)^0.5≈1.534, yielding damped_growth=0.267 and momentum_pred≈3870—a more moderate extrapolation that better reflects the 2-week trend rather than a single-week jump.", "title": "Multi-week geometric-mean momentum for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The momentum component uses the geometric mean of the two most recent week-over-week ratios (2516/1440≈1.747 and 1440/1070≈1.346), giving geo_mean≈1.534 rather than the single most recent ratio 1.747. The resulting momentum_pred should be lower than the parent's (≈3870 vs ≈4757), pulling the blended forecast below the parent's prediction while remaining above the pure seasonal component."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4327.065714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped momentum blend with seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv. Filter to rows with finite admissions
     and date <= min(issue_date, target_end_date). Sort by date.
  2. If no valid rows, write 0.0.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. Helper nearest_value(d): find the observation closest in calendar date
     to d, returning its value only if within 14 days, else None.
  5. If lag_days <= 28 (short-lag branch):
     a. Seasonal component:
        - tp = nearest_value(target_end_date - 364 days)  [prior-year target week]
        - rp = nearest_value(last_date - 364 days)         [prior-year reference week]
        - If both found, rp > 0, and last_val is finite:
          scale = clip(last_val / rp, 0.25, 4.0)
          seasonal_pred = tp * scale
        - Else: seasonal_pred = tp if tp is not None else last_val
     b. Momentum component:
        - If n >= 2 and prev_val > 0:
          growth = last_val / prev_val
          damped_growth = 0.5 * (growth - 1.0)
          weeks_ahead = lag_days / 7.0
          momentum_pred = last_val * (1.0 + damped_growth) ** weeks_ahead
        - Else: momentum_pred = last_val
     c. pred = 0.7 * seasonal_pred + 0.3 * momentum_pred
  6. If lag_days > 28 (long-lag branch):
     - pred = nearest_value(target_end_date - 364 days) if found else last_val
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale: In the short-lag case, the last few weeks may show strong acceleration
(e.g., week-over-week ratios of 1.35 then 1.75). The parent's seasonal ratio
applied to the prior-year target week may under-predict if the current season
continues to outpace last year's trajectory. A damped momentum term (damping 0.5
on the most recent growth rate) adds a modest upward correction. The 0.7 weight
on the seasonal component guards against over-extrapolation on declining origins.

Fallback: If any intermediate value in the short-lag blend is non-finite, use
seasonal_pred alone; if seasonal_pred is also non-finite, use last_val.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap_days=14):
    """Find the value closest in calendar date to target_date.
    Returns the value if within max_gap_days, else None."""
    if len(dates) == 0:
        return None

    dt_array = np.array(dates, dtype="datetime64[ns]")
    target = np.datetime64(target_date)

    idx = np.searchsorted(dt_array, target)

    # Examine neighbors: idx-1 and idx
    candidates = []
    if idx > 0:
        candidates.append(idx - 1)
    if idx < len(dt_array):
        candidates.append(idx)

    if not candidates:
        return None

    # Find the candidate with minimum absolute gap
    best_idx = min(candidates, key=lambda i: abs(dt_array[i] - target))

    gap_days = abs(dt_array[best_idx] - target) / np.timedelta64(1, "D")

    if gap_days <= max_gap_days:
        return values[best_idx]
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    # Upper bound for filtering: observations published by issue_date
    upper_bound = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[df["admissions"].notna()]
    df = df[df["date"] <= upper_bound]
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].astype(float).tolist()
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]
    lag_days = (target_end_date - last_date).days

    prediction = None

    if lag_days <= 28:
        # Short-lag branch: blend seasonal ratio with damped momentum
        target_prior = target_end_date - pd.Timedelta(days=364)
        ref_prior = last_date - pd.Timedelta(days=364)

        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        rp = nearest_value(dates, values, ref_prior, max_gap_days=14)

        # Seasonal component
        if tp is not None and rp is not None and rp > 0 and np.isfinite(last_val):
            scale = last_val / rp
            scale = float(np.clip(scale, 0.25, 4.0))
            seasonal_pred = tp * scale
        else:
            seasonal_pred = tp if tp is not None else last_val

        # Momentum component
        if n >= 2 and values[-2] > 0 and np.isfinite(values[-2]):
            prev_val = values[-2]
            growth = last_val / prev_val
            damped_growth = 0.5 * (growth - 1.0)
            weeks_ahead = lag_days / 7.0
            momentum_pred = last_val * (1.0 + damped_growth) ** weeks_ahead
        else:
            momentum_pred = last_val

        # Blend
        if np.isfinite(seasonal_pred) and np.isfinite(momentum_pred):
            prediction = 0.7 * seasonal_pred + 0.3 * momentum_pred
        elif np.isfinite(seasonal_pred):
            prediction = seasonal_pred
        else:
            prediction = last_val

    else:
        # Long-lag branch: seasonal naive (prior-year same week)
        target_prior = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        prediction = tp if tp is not None else last_val

    # Final validation and clamping
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        if np.isfinite(last_val) and last_val >= 0:
            prediction = last_val
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(prediction, 2)}, f)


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
