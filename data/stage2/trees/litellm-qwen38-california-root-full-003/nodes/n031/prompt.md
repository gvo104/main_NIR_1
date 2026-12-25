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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d001", "hypothesis": "The parent's pure ratio forecast can be biased when the local trend is strong (early-season ramp-up). Blending the ratio-based forecast with a 6-point linear trend extrapolation at 50/50 weight captures both the seasonal scale and the local momentum, reducing error when the ratio is inflated or deflated by early-season noise.", "implementation_instructions": "Modify the short-lag branch (gap <= 21 days) as follows: 1) Compute the ratio-based forecast exactly as the parent does (seasonal_base * latest_valid_ratio). 2) Fit OLS to the last 6 observations (x=0..5, y=admissions) and extrapolate to the target week index (x = 5 + gap/7, where gap = (target_end_date - last_date).days). Clip trend prediction to >= 0. 3) Final prediction = 0.5 * ratio_forecast + 0.5 * trend_forecast. 4) Fallbacks: if fewer than 6 observations, use only the ratio forecast (parent behavior). If OLS slope is negative and the trend prediction is < 0, clip to 0. If no valid seasonal base, fall back to trend alone. 5) Clip final to [0, inf), ensure finite. Required inputs: history.csv, task.json. Uses only numpy for OLS (or manual slope/intercept computation).", "rationale": "In the short_lag fixed input, the last 6 observations (30, 30, 70, 130, 89, 142) show a strong upward trend. The ratio forecast gives ~282 (459 * 142/231) while the trend extrapolation gives ~181. A blend (~231) hedges between the two signals. The 6-pair ratio average (n006) overfit, but a trend component uses a fundamentally different mechanism (local slope vs. seasonal scaling).", "title": "Short-lag blend of seasonal ratio and linear trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction should be approximately 231 (50/50 blend of ratio ~282 and trend ~181), which is strictly between the pure ratio forecast (~282) and the pure trend extrapolation (~181)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 481.568852718579. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag latest-pair 364-day ratio for weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap <= 21 days (short-lag branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. Find the nearest observation to target_ly; accept as seasonal base only if
      within 21 days and value > 0.
   c. Scan the last up to 3 observations (newest first); for each, find the
      nearest observation 364 days earlier. If within 21 days and value > 0,
      compute ratio = current / prior and stop.
   d. Prediction = seasonal_base * ratio (or just seasonal_base if no valid ratio).
3. If gap > 21 days (long-lag branch): prediction = last finite observation.

Rationale: The parent's 6-pair ratio average overfits seasonal scale, producing
worse MAE (779.63) than simple persistence (525.77). Using only the newest valid
364-day pair gives a less biased current-season scale, especially when early-season
prior-year denominators are small or from a different epidemic phase.

Fallbacks:
- No finite rows: write 0.
- Fewer than 3 finite rows: write mean of finite values.
- No valid seasonal base: use last finite value.
- No valid ratio: use seasonal base alone.
- Non-finite or negative prediction: clip to 0.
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

    if not base_accepted:
        # No valid base: use last finite value
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Scan last up to 3 finite rows from newest to oldest for a valid ratio ---
    ratio = None
    recent = df.tail(3)

    for i in range(len(recent) - 1, -1, -1):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])

        prior_target = d - pd.Timedelta(days=364)

        # Find nearest observation to prior_target in the full history
        prior_diffs = (df["date"] - prior_target).abs()
        prior_idx = prior_diffs.idxmin()
        prior_diff_days = prior_diffs.loc[prior_idx].days
        w = float(df["admissions"].iloc[prior_idx])

        if prior_diff_days <= 21 and w > 0:
            ratio = v / w
            break

    # --- Compute prediction ---
    if ratio is not None:
        pred = seasonal_base * ratio
    else:
        pred = seasonal_base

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
