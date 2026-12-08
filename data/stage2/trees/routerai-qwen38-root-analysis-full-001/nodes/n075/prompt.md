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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "For origins with target_lag > 60 days, the last observation is in spring and its point-ratio (clipped to 2.0) over-predicts fall intensity. Using the ratio of current-season peak (max admissions Oct 1–last obs) to prior-season peak (max admissions Oct 1–Apr 30 of prior year) gives a more robust intensity signal. Expected to reduce MAE on the 7 long-lag origins without affecting short-lag origins.", "implementation_instructions": "Read inputs as before. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 60: use multi-week averaged seasonal ratio (same as Direction 1: average last 6 weekly ratios, clip [0.5,2.0], multiply by S_target). If lag_days > 60: define current_season_mask = (date >= Oct 1 of the year containing last_obs_date) & (date <= last_obs_date); prior_season_mask = (date >= Oct 1 of prior year) & (date <= Apr 30 of prior year). current_peak = max(admissions in current_season_mask); prior_peak = max(admissions in prior_season_mask). If prior_peak > 0: peak_ratio = clip(current_peak / prior_peak, 0.5, 2.0); prediction = S_target * peak_ratio. If prior_peak <= 0 or S_target is None/zero: fall back to overall mean of all admissions. Ensure finite and nonnegative. Write to ./working/prediction.json.", "rationale": "Parent n036 applies the same point-ratio to all origins. For long_lag (lag=203), the last obs is 2024-04-27 (2337) and its 364d-prior is ~2023-04-29 (909), giving ratio 2.57 clipped to 2.0, predicting 3422*2.0=6844. But the current season peak is 5911 (2024-03-23), and the prior season peak is likely ~4000-5000, giving a more moderate ratio of ~1.2-1.5. Ancestor n017 tried peak-ratio but used a 26-week sliding window that captured off-season; using full Oct–Apr season windows fixes this.", "title": "Season-peak ratio for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-27", "2023-11-18"], "expected": "Branch taken: lag=203 > 60, so season-peak ratio path. S_target = 3422 (2023-11-18 from calendar_rows). current_peak = 5911 (2024-03-23, max in Oct 2023–Apr 2024). prior_peak = max admissions in Oct 2022–Apr 2023 (available in 83-row history). Prediction = 3422 * clip(5911/prior_peak, 0.5, 2.0), which should be in range [1711, 6844]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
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
