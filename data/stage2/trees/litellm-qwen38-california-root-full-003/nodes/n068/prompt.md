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

sample_id: n068. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d000", "hypothesis": "Using only the most recent prior year (k=1) for the long-lag seasonal anchor avoids dilution from older, potentially different-intensity seasons. The multi-year average in the parent pulled the forecast toward older-year values, increasing MAE from 516.03 (n015) to 576.92. Reverting to single-year should recover the n015-level performance on the 7 long-lag origins.", "implementation_instructions": "In the long-lag branch (gap > 21 days), change the collection loop to use only k=1 (target_k = target_end_date - 364 days). Collect all observations within 28 days of target_k. The forecast is the mean of collected values. Fallbacks: if no observations found in the k=1 window, fall back to the last finite observation. If no finite rows exist, predict 0. If fewer than 3 finite rows, predict their mean. Clip to >= 0 and ensure finite. The short-lag branch (gap <= 21) remains persistence (last finite observation). Required inputs: history.csv (date, admissions), task.json (target_end_date).", "rationale": "n015 (single-year seasonal naive for long-lag) achieved MAE 516.03, while the parent (multi-year average) achieved 576.92. The 60.9 MAE degradation across 7 origins indicates the additional years' data is harmful, likely because older seasons had different intensity levels that bias the mean away from the current season's level.", "title": "Single-year seasonal anchor for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Forecast equals the mean of observations within 28 days of 2023-11-18 (the k=1 anchor); no observations from the k=2 window near 2022-11-20 are included in the average."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 576.9209243697479. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal average for long-lag forecasting of weekly California influenza
hospital admissions.

Mechanism:
- When the gap between the last observation and target_end_date exceeds 21 days
  (long-lag branch), we average prior-year same-week observations across all
  available years. For k = 1, 2, 3, we compute target_k = target_end_date - 364*k
  days and collect all observations within 28 days of target_k. The forecast is
  the mean of all collected values. This reduces variance from single-year
  anomalies by pooling multiple years of seasonal data.
- When the gap is 21 days or less (short-lag branch), we use persistence
  (last finite observation).

Fallbacks:
- No finite rows: predict 0.
- Fewer than 3 finite rows: predict mean of finite rows.
- No observations found in any prior-year window: fall back to last finite value.
- Non-finite prediction: replace with 0.
- All predictions clipped to >= 0.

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
        # Long-lag branch: multi-year seasonal average
        collected = []
        for k in range(1, 4):
            target_k = target_end_date - pd.Timedelta(days=364 * k)
            mask = (df["date"] - target_k).abs() <= pd.Timedelta(days=28)
            if mask.any():
                collected.extend(df.loc[mask, "admissions"].tolist())

        if collected:
            pred = float(np.mean(collected))
        else:
            # No observations found in any prior-year window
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
