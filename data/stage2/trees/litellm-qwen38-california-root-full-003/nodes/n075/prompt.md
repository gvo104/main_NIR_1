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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "When the current flu season runs at a different intensity than last year, pure SWLY carries a constant multiplicative bias. Scaling SWLY by the ratio of the recent 4-week mean to the last-year same-period 4-week mean corrects for inter-season intensity differences while preserving the seasonal shape. Expected benefit: reduces systematic under- or over-forecasting on seasons that deviate from last year's level.", "implementation_instructions": "1. Read inputs, filter to date <= min(issue_date, target_end_date). If no rows, write 0.0. 2. Compute SWLY: target_ly = target_end_date - 364 days. Use exact match, else median within ±14 days, else closest row. Call this swly_val. 3. Compute recent_avg = mean of last min(4, n) admissions values. 4. Compute ly_anchor_date = last_observed_date - 364 days. Collect retained rows within ±14 days of ly_anchor_date. If non-empty, ly_recent_avg = their mean. 5. If ly_recent_avg > 0: prediction = swly_val * (recent_avg / ly_recent_avg). Else: prediction = swly_val. 6. Fallback: if n < 2, set prediction = swly_val directly. 7. Clamp to nonnegative finite float. Write to ./working/prediction.json.", "rationale": "In the short_lag case, the recent 4-week values (70, 130, 89, 142; mean ~108) are far below the SWLY value of 459, indicating the 2024-25 season is running at a lower intensity than 2023-24 in this period. A ratio adjustment would scale the SWLY anchor downward, producing a forecast between the EWA (~115) and the raw SWLY (459), likely closer to the true value than either extreme.", "title": "SWLY scaled by recent-to-last-year intensity ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction is strictly less than 459 (the raw SWLY value) because the recent 4-week mean (~108) is below the last-year same-period mean (which includes values 231 and 459, giving a mean well above 108), so the ratio is less than 1."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 703.4291354125543. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Exponentially Weighted Recent Average for Short-Lag Origins with seasonal
anchor for long-lag origins.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort, and retain rows with
   date <= min(issue_date, target_end_date).
2. Compute lag_days = target_end_date - max(retained dates).
3. If lag_days <= 28 (short-lag branch):
   a. Take the last min(4, n) retained observations in chronological order.
   b. Compute EWA with decay factor 0.7: assign weights [0.7^(k-1) for k in
      1..m] where m is the number of observations (most recent gets weight
      1.0, next 0.7, etc.), normalize weights to sum to 1, and compute the
      weighted sum of admissions.
   c. Fallback: if n < 2, use the single available value. If n == 0, write 0.0.
4. Otherwise (long-lag seasonal branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. If any retained row has date exactly equal to target_ly, write the
      median of its admissions (exact same-week-last-year anchor).
   c. If no exact date, collect retained rows within ±14 days of target_ly
      and write their median.
   d. If that set is empty, write the admission value of the retained row
      closest to target_ly.

Applicability: Designed for origins where the last released observation
lags target_end_date by up to 28 days (short-lag) or more (long-lag seasonal).
The EWA smooths single-week anomalies on short-lag origins while the seasonal
anchor provides a stable signal for long-lag origins.

Deviation from parent: The parent uses only the last observation for
short-lag origins. This implementation replaces that with an exponentially
weighted average of the last 4 observations (decay 0.7), which smooths
single-week anomalies while retaining responsiveness to the current level.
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

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no rows remain ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Compute lag_days ---
    max_date = df["date"].iloc[-1]
    lag_days = (target_end_date - max_date).days

    # --- Short-lag branch: lag_days <= 28 ---
    if lag_days <= 28:
        # Take the last min(4, n) observations in chronological order
        m = min(4, n)
        recent = df["admissions"].iloc[-m:].values  # chronological order

        if m == 1:
            pred = float(recent[0])
        else:
            # Weights: most recent gets 0.7^0 = 1.0, next 0.7^1, etc.
            # recent is in chronological order, so recent[-1] is most recent
            # For index i (0-based from oldest), weight = 0.7^(m-1-i)
            weights = np.array([0.7 ** (m - 1 - i) for i in range(m)])
            # weights[0] = 0.7^(m-1) (oldest), weights[-1] = 0.7^0 = 1.0 (most recent)
            weights = weights / weights.sum()
            pred = float(np.dot(weights, recent))
    else:
        # --- Long-lag seasonal branch ---
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Check for exact date match first
        exact_mask = df["date"] == target_ly
        exact_rows = df[exact_mask]

        if len(exact_rows) >= 1:
            pred = float(exact_rows["admissions"].median())
        else:
            # Collect rows within ±14 days of target_ly
            window_start = target_ly - pd.Timedelta(days=14)
            window_end = target_ly + pd.Timedelta(days=14)
            mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            in_window = df[mask]

            if len(in_window) >= 1:
                pred = float(in_window["admissions"].median())
            else:
                # Fallback: single closest observation to target_ly
                diffs = (df["date"] - target_ly).abs()
                idx = diffs.idxmin()
                pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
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
