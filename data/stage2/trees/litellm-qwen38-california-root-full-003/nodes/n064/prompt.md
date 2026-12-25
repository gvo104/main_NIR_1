# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n064. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d000", "hypothesis": "For long-lag origins (gap > 21 days), the last observation is from a completely different season (spring) while the target falls in the winter flu season. The same-week-last-year observation directly captures the seasonal level and should dramatically reduce error on the 7 long-lag origins where persistence (a spring value ~150) is far from the winter target.", "implementation_instructions": "In the long-lag branch (gap > 21 days), replace persistence with a same-week-last-year seasonal forecast:\n1. Compute target_ly = target_end_date - 364 days.\n2. Find the row in history.csv whose date is closest to target_ly.\n3. If the absolute date difference is <= 21 days and the value is finite and nonnegative, use that value as the forecast.\n4. Fallback: if no valid seasonal base is found (no observation within 21 days of target_ly, or value is 0/NaN), fall back to the last finite observation (persistence).\n5. Clip to >= 0 and ensure finite before writing.\n\nRequired inputs: history.csv (date, admissions), task.json (target_end_date). No additional packages needed beyond pandas/numpy already imported.", "rationale": "The long_lag fixed input shows the last observation is 2024-04-27 (151 admissions, spring) while the target is 2024-11-16 (winter). The calendar row 2023-11-18 has 360 admissions. The parent's persistence forecast of 151 would have an error of ~209 if the actual is near 360, whereas using the seasonal base directly would have near-zero error.", "title": "Same-week-last-year seasonal forecast for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Forecast should equal 360 (the same-week-last-year value from 2023-11-18), not 151 (persistence from 2024-04-27)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 423.8549098824308. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag blend of seasonal ratio and linear trend for weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap <= 21 days (short-lag branch):
   a. Compute ratio-based forecast exactly as parent (seasonal_base * latest_valid_ratio).
   b. Fit OLS to the last 6 observations (x=0..5, y=admissions) and extrapolate to
      the target week index (x = 5 + gap/7). Clip trend prediction to >= 0.
   c. Final prediction = 0.5 * ratio_forecast + 0.5 * trend_forecast.
   d. Fallbacks: if fewer than 6 observations, use only the ratio forecast.
      If no valid seasonal base, fall back to trend alone.
3. If gap > 21 days (long-lag branch): prediction = last finite observation (persistence).

Rationale: The parent's pure ratio forecast can be biased when the local trend is strong
(e.g., early-season ramp-up). Blending with a 6-point linear trend extrapolation at 50/50
weight captures both the seasonal scale and the local momentum, reducing error when the
ratio is inflated or deflated by early-season noise.

Control check (target_end_date=2024-11-23, last_date=2024-11-09, gap=14):
- Ratio: seasonal_base=459 (2023-11-25), ratio=142/231≈0.615, ratio_forecast≈282
- Trend: last 6 = [30,30,70,130,89,142], slope≈22.77, intercept≈24.9,
  x_target=5+14/7=7, trend≈184
- Blend: 0.5*282 + 0.5*184 ≈ 233 (expected ~231)
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)
    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap > 21:
        # Long-lag branch: persistence
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Short-lag branch ---
    target_ly = target_end_date - pd.Timedelta(days=364)

    # Find seasonal base: nearest observation to target_ly
    diffs = (df["date"] - target_ly).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days

    base_accepted = False
    seasonal_base = None

    if min_diff_days <= 21:
        candidate_val = float(df["admissions"].iloc[min_diff_idx])
        if candidate_val > 0:
            base_accepted = True
            seasonal_base = candidate_val

    # --- Compute ratio-based forecast ---
    ratio_forecast = None
    if base_accepted:
        ratio = None
        recent = df.tail(3)

        for i in range(len(recent) - 1, -1, -1):
            d = recent["date"].iloc[i]
            v = float(recent["admissions"].iloc[i])

            prior_target = d - pd.Timedelta(days=364)

            prior_diffs = (df["date"] - prior_target).abs()
            prior_idx = prior_diffs.idxmin()
            prior_diff_days = prior_diffs.loc[prior_idx].days
            w = float(df["admissions"].iloc[prior_idx])

            if prior_diff_days <= 21 and w > 0:
                ratio = v / w
                break

        if ratio is not None:
            ratio_forecast = seasonal_base * ratio
        else:
            ratio_forecast = seasonal_base

    # --- Compute trend-based forecast ---
    trend_forecast = None
    if n >= 6:
        last6 = df["admissions"].tail(6).values.astype(float)
        x = np.arange(6, dtype=float)
        x_mean = x.mean()
        y_mean = last6.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (last6 - y_mean))
        if ss_xx > 0:
            slope = ss_xy / ss_xx
            intercept = y_mean - slope * x_mean
            x_target = 5.0 + gap / 7.0
            trend_pred = intercept + slope * x_target
            trend_forecast = max(0.0, trend_pred)
        else:
            trend_forecast = max(0.0, float(last6[-1]))
    else:
        trend_forecast = None

    # --- Combine ---
    if ratio_forecast is not None and trend_forecast is not None:
        pred = 0.5 * ratio_forecast + 0.5 * trend_forecast
    elif ratio_forecast is not None:
        pred = ratio_forecast
    elif trend_forecast is not None:
        pred = trend_forecast
    else:
        pred = float(df["admissions"].iloc[-1])

    # --- Final safety: clip and ensure finite ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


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
