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

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "The 6-point OLS trend is biased when early observations in the window come from a different seasonal regime (e.g., early-season low values of 30 mixed with peak-season values of 130-142). A 3-point trend better captures the current local level and trajectory, reducing the trend component's over-extrapolation and lowering MAE on the 28 short-lag origins.", "implementation_instructions": "In the short-lag branch, change the trend computation from 6 points to 3 points:\n1. Use df['admissions'].tail(3).values.astype(float) instead of .tail(6).\n2. Set x = np.arange(3, dtype=float) (i.e., x = 0, 1, 2).\n3. Compute OLS slope and intercept as before (ss_xx, ss_xy).\n4. Set x_target = 2.0 + gap / 7.0 (since the last point is at index 2).\n5. trend_forecast = max(0.0, intercept + slope * x_target).\n6. Fallback: if n < 3, set trend_forecast = None (the existing fallback logic handles this by using ratio alone or last observation).\n7. Keep the 50/50 blend weight unchanged. Keep all other logic (ratio computation, seasonal base search, safety clips) identical to the parent.\n\nRequired inputs: same as parent (history.csv, task.json). No new packages needed.", "rationale": "In the short_lag case, the last 6 values are [30, 30, 70, 130, 89, 142]. The 6-point OLS gives a trend forecast of ~184 at the target, while the last 3 values [130, 89, 142] give a 3-point trend of ~138. The recent level is clearly around 130-142, not 184, indicating the 6-point window is contaminated by early-season observations.", "title": "3-point trend window for short-lag blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Trend component should be approximately 138 (3-point OLS on [130,89,142] extrapolated to x_target=4), not ~184 (6-point). The final blend should be approximately 0.5*282 + 0.5*138 = 210, lower than the parent's ~233."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
