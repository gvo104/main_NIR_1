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

sample_id: n074. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d000", "hypothesis": "Averaging the last 6 weekly point-ratios (obs_i / nearest(obs_i_date - 364)) reduces variance in the intensity estimate compared to using only the most recent single ratio. Expected to reduce MAE on short-lag origins (28 of 35) where week-to-week ratio noise is largest, while preserving long-lag performance since the mechanism is identical for all origins.", "implementation_instructions": "Read history.csv and task.json as before. Compute S_target = nearest observation to (target_end_date - 364d) within ±14d, then ±28d. Let k = min(6, len(df)). For each of the last k observations (date_i, val_i), find nearest observation to (date_i - 364d) within ±14d then ±28d; if found and >0, compute ratio_i = val_i / that_value. Let valid_ratios be the list of computed ratios. If len(valid_ratios) >= 2: avg_ratio = mean(valid_ratios), clip to [0.5, 2.0], prediction = S_target * avg_ratio. If len(valid_ratios) == 1: prediction = S_target * clip(valid_ratios[0], 0.5, 2.0). If len(valid_ratios) == 0 or S_target is None/zero: fall back to mean of observations in target month ± 1 month; if empty, overall mean. Ensure finite and nonnegative. Write to ./working/prediction.json.", "rationale": "Parent n036 (MAE 6638) uses only the last observation's ratio. Ancestor n007 (MAE 6252) used a 'recency adjustment' that outperformed the single-point approach. The 386-point MAE gap suggests the single-point ratio is noisier than a multi-week average. The short_lag recent rows show ratios varying week to week (e.g., 2516/2776≈0.91 vs 1440/~1200≈1.2), confirming meaningful variance that averaging would smooth.", "title": "Multi-week averaged seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Prediction equals S_target * clip(mean of last 6 valid weekly ratios, 0.5, 2.0) where S_target = 4387 (nearest to 2023-11-25). The 2024-11-09 ratio is 2516/2776≈0.91; the 2024-11-02 ratio uses its own 364d-prior. Prediction should be in range [2193, 8774]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6638.4299622453445. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Uniform seasonal point-ratio for one-week-ahead forecasting of weekly US influenza hospital admissions.

Mechanism:
- Computes S_target: the nearest observation to (target_end_date - 364 days), searched within ±14 then ±28 days.
- Computes S_recent: the nearest observation to (last_obs_date - 364 days), searched within ±14 then ±28 days.
- For ALL origins (regardless of lag): if S_recent is found and > 0, compute ratio = last_obs_value / S_recent,
  clip to [0.5, 2.0], and set prediction = S_target * ratio.
- If S_recent is not found or is zero, fall back to prediction = S_target.
- If S_target is not found or is zero, fall back to mean of observations in target month ± 1 month;
  if that subset is empty, use overall mean.
- Ensure the final prediction is finite and nonnegative.

Deviation from parent (n017):
- Removed the h <= 4 / h > 4 branch split. The parent used a season-peak intensity ratio
  (peak of recent 26-week window / peak of prior 26-week window, clipped to [0.3, 3.0]) for
  long-lag origins. The direction identifies that the "prior window" in the parent actually
  captures the off-season (May–Oct) rather than the prior flu season, inflating the ratio
  and over-predicting November. The uniform point-ratio (last_obs / its own 364-day-prior
  reference) compares the same seasonal phase across years and should reduce long-lag MAE
  while preserving short-lag performance.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Last observation
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        # Step 1: Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        # Try wider window if not found
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            # Step 2: Compute S_recent (seasonal reference for last observation)
            seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
            S_recent = find_nearest_value(df, seasonal_recent_date, window_days=14)

            if S_recent is None:
                S_recent = find_nearest_value(df, seasonal_recent_date, window_days=28)

            if S_recent is not None and S_recent > 0:
                # Uniform point-ratio for all origins
                ratio = last_obs_value / S_recent
                ratio = float(np.clip(ratio, 0.5, 2.0))
                prediction = S_target * ratio
            else:
                # S_recent not found or zero: use pure seasonal naive
                prediction = S_target
        else:
            # S_target not found or zero: fallback to mean of observations in target month ± 1 month
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,  # month - 1
                target_month,
                (target_month % 12) + 1,  # month + 1
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
