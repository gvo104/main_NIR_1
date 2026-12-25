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

sample_id: n032. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d000", "hypothesis": "In the short-lag regime (gap≤21 days), the ratio of the last observation to its 364-day-prior counterpart captures inter-season intensity change. Multiplying this ratio by the prior-year target-week value yields a forecast that adapts to the current season's level while preserving seasonal timing. This should reduce MAE vs. pure persistence when the current season is at a different intensity than last year, which is the dominant case (28 of 35 origins).", "implementation_instructions": "1. Read history.csv and task.json as in parent. Parse dates, coerce admissions to numeric, keep finite rows, sort by date. 2. Compute gap = (target_end_date - last_date).days. 3. If gap <= 21 (short-lag branch): a) Let D = last observation date, V = last observation value. b) Find the observation with date closest to D - 364 days (within 21 days tolerance). Call it V_ly. c) Find the observation with date closest to target_end_date - 364 days (within 21 days tolerance). Call it T_ly_val. d) If V_ly is found and V_ly > 0 and T_ly_val is finite: forecast = T_ly_val * (V / V_ly). e) Else: forecast = V (persistence fallback). 4. If gap > 21 (long-lag branch): use the parent's logic (nearest observation to target_end_date - 364 days; if none within 21 days, try target_end_date - 728 days; else last finite value). 5. Fallbacks: no finite rows → 0; fewer than 3 rows → mean of finite rows; non-finite result → 0; clip to >= 0. 6. Write to ./working/prediction.json.", "rationale": "In the short_lag case, the last observation is 142 (2024-11-09) while last year's same week is 459 (2023-11-25), indicating a much weaker current season. Pure persistence (142) likely under-forecasts the ramp-up over the next 2 weeks, while pure seasonal naive (459) over-forecasts. The ratio 142/231≈0.61 applied to 459 gives ≈282, a middle-ground estimate that accounts for both the seasonal shape and current intensity.", "title": "Ratio-adjusted seasonal naive for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Short-lag branch taken (gap=14). V=142 (2024-11-09), V_ly=231 (2023-11-11), T_ly_val=459 (2023-11-25). Forecast = 459*(142/231) ≈ 282.2, distinct from parent's persistence value of 142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag seasonal naive anchor for weekly California influenza hospital admissions.

Mechanism:
- When the gap between the last observation and target_end_date exceeds 21 days,
  the recent observations are off-season (e.g., spring data used to forecast autumn).
  In this case, we use the nearest prior-year same-week observation
  (target_end_date - 364 days) as the forecast, preserving seasonal timing
  without off-season scaling.
- When the gap is 21 days or less, we use the last finite observation (persistence).

Fallbacks:
- If no finite rows: predict 0.
- If fewer than 3 finite rows: predict mean of finite rows.
- If no observation within 21 days of target_ly: use mean of finite rows within
  21 days of target_ly - 364 days (two years prior); if none, use last finite value.
- Non-finite predictions are replaced with 0.

Deviation: None from the stated plan.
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
    df = df[df["admissions"].notna()].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap > 21:
        # Long-lag branch: use nearest prior-year same-week observation
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Find nearest row to target_ly
        diffs = (df["date"] - target_ly).abs()
        min_diff_idx = diffs.idxmin()
        min_diff_days = diffs.loc[min_diff_idx].days

        if min_diff_days <= 21:
            candidate = float(df["admissions"].iloc[min_diff_idx])
            if np.isfinite(candidate):
                pred = candidate
            else:
                # Non-finite candidate, fall through to last finite value
                pred = float(df["admissions"].iloc[-1])
        else:
            # No candidate within 21 days of target_ly
            # Try target_ly - 364 days (two years before target)
            target_ly2 = target_ly - pd.Timedelta(days=364)
            diffs2 = (df["date"] - target_ly2).abs()
            mask = diffs2 <= pd.Timedelta(days=21)
            if mask.any():
                pred = float(df.loc[mask, "admissions"].mean())
            else:
                pred = float(df["admissions"].iloc[-1])
    else:
        # Short-lag branch: persistence
        pred = float(df["admissions"].iloc[-1])

    # --- Final checks: ensure finite and nonnegative ---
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
