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

sample_id: n076. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d000", "hypothesis": "The parent's pure seasonal ratio (MAE 6638) is worse than the persistence baseline (MAE 6333) and n007 (MAE 6252), indicating the ratio introduces net error. Blending the seasonal-ratio prediction with the last observation's value, weighted by lag distance, preserves seasonal information when reliable (short lag) and defers to persistence when the seasonal reference is distant and uncertain (long lag). Expected effect: MAE improvement of 200-400 over the parent, approaching or beating n007.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute h = (target_end_date - last_obs_date).days / 7.0. Compute S_target via find_nearest_value at target_end_date - 364 days (±14 then ±28). Compute S_recent via find_nearest_value at last_obs_date - 364 days (±14 then ±28). If both S_target > 0 and S_recent > 0: raw_ratio = last_obs_value / S_recent, clipped to [0.3, 3.0]. seasonal_pred = S_target * raw_ratio. Determine alpha: if h <= 2, alpha = 1.0; elif h <= 4, alpha = 0.75; elif h <= 8, alpha = 0.5; else alpha = 0.3. prediction = alpha * seasonal_pred + (1 - alpha) * last_obs_value. Fallbacks: if S_target not found or zero, use persistence (last_obs_value). If S_recent not found or zero, use persistence. If len(df) == 0, prediction = 0. Ensure finite nonnegative output. Required inputs: history.csv, task.json. No learned components; deterministic arithmetic only.", "rationale": "The persistence baseline n000 achieves MAE 6332.71, which is 306 points better than the parent's 6638.43. The parent's seasonal ratio mechanism, despite being theoretically motivated, adds more error than it removes across the 35 origins. The 28 short-lag origins (14-day lag) should benefit from seasonal information, while the 7 long-lag origins (161-203 days) likely suffer from noisy or biased seasonal references computed from sparse prior-year data.", "title": "Lag-adaptive blend of seasonal ratio and persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "h = (2024-11-23 - 2024-11-09)/7 = 2.0, so alpha = 1.0. S_target = 4387 (2023-11-25), S_recent = 2776 (2023-11-11). ratio = 2516/2776 ≈ 0.906, clipped stays 0.906. seasonal_pred = 4387*0.906 ≈ 3975. prediction = 1.0*3975 + 0.0*2516 ≈ 3975. Branch: alpha=1.0, pure seasonal ratio output."}}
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
Multi-week mean seasonal ratio for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference S_target for the target week (target_end_date - 364 days)
  using nearest-observation search (±14 then ±28 days).
- For short-lag origins (h <= 4 weeks): uses the single-observation ratio
  (last_obs / its own S_recent), clipped to [0.5, 2.0], multiplied by S_target.
- For long-lag origins (h > 4 weeks): takes the last K = min(6, len(df)) rows.
  For each row, finds its seasonal reference S_i via nearest-observation search at
  date_i - 364 days (±14 then ±28). Computes ratio_i = admissions_i / S_i.
  If at least 2 valid ratios exist, computes mean_ratio = mean(ratios), clipped to
  [0.5, 2.0], and prediction = S_target * mean_ratio.
  If fewer than 2 valid ratios, falls back to single last-obs ratio.

Rationale:
A single observation's ratio is noisy, especially during the steep decline phase where
week-to-week values change rapidly. Averaging the ratio over the last 6 observations
smooths this noise and produces a more stable season-intensity estimate, reducing
variance in long-lag predictions where the last observation is already 23+ weeks
before the target.

Applicability:
- Best for origins where the last observation is more than 4 weeks before the target.
- For short-lag origins, behaves as a simple seasonal ratio adjustment.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If S_target still not found or is zero, use mean of observations in same month ± 1 month.
3. If that subset is empty, use overall mean.
4. If fewer than 2 valid ratios in the long-lag branch, fall back to single last-obs ratio.
5. Ensure finite nonnegative output.

Deviation from direction: None. Implemented as specified.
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

        # Horizon in weeks (calendar-based)
        h = (target_end_date - last_obs_date).days / 7.0

        # Step 1: Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        # Try wider window if not found
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: single-observation ratio
                seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
                S_recent = find_nearest_value(df, seasonal_recent_date, window_days=14)
                if S_recent is None:
                    S_recent = find_nearest_value(
                        df, seasonal_recent_date, window_days=28
                    )

                if S_recent is not None and S_recent > 0:
                    ratio = last_obs_value / S_recent
                    ratio = float(np.clip(ratio, 0.5, 2.0))
                    prediction = S_target * ratio
                else:
                    # S_recent not found or zero: use pure seasonal naive
                    prediction = S_target
            else:
                # Long-lag: multi-week mean seasonal ratio
                K = min(6, len(df))
                last_K = df.iloc[-K:]

                ratios = []
                for i in range(len(last_K)):
                    date_i = last_K["date"].iloc[i]
                    value_i = float(last_K["admissions"].iloc[i])

                    seasonal_ref_date = date_i - pd.Timedelta(days=364)
                    S_i = find_nearest_value(df, seasonal_ref_date, window_days=14)
                    if S_i is None:
                        S_i = find_nearest_value(df, seasonal_ref_date, window_days=28)

                    if S_i is not None and S_i > 0:
                        ratio_i = value_i / S_i
                        ratios.append(ratio_i)

                if len(ratios) >= 2:
                    mean_ratio = float(np.mean(ratios))
                    mean_ratio = float(np.clip(mean_ratio, 0.5, 2.0))
                    prediction = S_target * mean_ratio
                else:
                    # Fall back to single last-obs ratio
                    seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
                    S_recent = find_nearest_value(
                        df, seasonal_recent_date, window_days=14
                    )
                    if S_recent is None:
                        S_recent = find_nearest_value(
                            df, seasonal_recent_date, window_days=28
                        )

                    if S_recent is not None and S_recent > 0:
                        ratio = last_obs_value / S_recent
                        ratio = float(np.clip(ratio, 0.5, 2.0))
                        prediction = S_target * ratio
                    else:
                        prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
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
