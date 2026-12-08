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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "Averaging the year-over-year ratio over the last 3 observations reduces estimation noise compared to the parent's single-observation ratio, yielding lower MAE on the 28 short-lag origins where weekly flu data exhibits high week-to-week variability around a smooth seasonal curve.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute h = (target_end_date - last_obs_date).days / 7.0. If h <= 4 (short-lag): (1) For each of the last 3 observations (or fewer if history is shorter), compute its 52-week-prior reference date (obs_date - 364 days) and find the nearest observation within ±14 days using the same find_nearest_value helper. (2) For each pair where both the observation and its reference are found and reference > 0, compute ratio_i = obs_i / ref_i. (3) If at least 2 ratios are available, compute mean_ratio = mean(ratios) and clip to [0.5, 2.0]. If only 1 ratio is available, use it directly (reduces to parent). If 0 ratios are available, fall back to pure S_target. (4) Compute S_target as in the parent (nearest observation to target_end_date - 364 days, ±14 then ±28). Prediction = S_target * clipped_mean_ratio. If S_target is None, use the parent's month-mean fallback. If h > 4 (long-lag), use the parent's logic unchanged (pure S_target). Fallback for zero denominators: skip any ratio where the 52-week-prior reference is 0 or not found.", "rationale": "In the short_lag case the last three observations (1070, 1440, 2516 on 2024-10-26 through 2024-11-09) show a steep rise; the parent uses only the final value (2516) to form the ratio, which amplifies any single-week anomaly. The calendar_rows confirm 2023-11-11 = 2776 is available as a 52-week-prior anchor, so all three ratios are computable.", "title": "Smoothed multi-observation seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction equals S_target * clip(mean(r1,r2,r3), 0.5, 2.0) where r_i = obs_i / nearest_52wk_prior(obs_i); since all three recent values are rising sharply relative to their prior-year references, the clipped mean ratio exceeds 1.0, so prediction > S_target (≈4387 from 2023-11-25)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6252.4585336739165. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Ratio with Recency Adjustment for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference for the target week (target_end_date - 364 days).
- For short-lag origins (h <= 4 weeks): computes a ratio of the last observation
  to its own 52-week-prior seasonal reference, clamps it to [0.5, 2.0], and
  multiplies it by the target's seasonal reference. This captures whether the
  current flu season is running stronger or weaker than last year at the same
  point in the season.
- For long-lag origins (h > 4 weeks): falls back to pure seasonal naive (S_target),
  since the last observation is likely in a different season and the ratio is
  uninformative.

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and both the target and last observation have valid 52-week-prior references
  in the history.
- Handles seasonal gaps by searching ±14 days for the nearest observation to
  the computed seasonal reference date.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in the same month ± 1 month
   as target_end_date.
3. If that subset is empty, use overall mean of all observations.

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
    # Find the row with the closest date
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

        # Step 2: Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        # Try wider window if not found
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: compute ratio adjustment
                seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
                S_recent = find_nearest_value(df, seasonal_recent_date, window_days=14)

                if S_recent is not None and S_recent > 0:
                    ratio = last_obs_value / S_recent
                    ratio = float(np.clip(ratio, 0.5, 2.0))
                    prediction = S_target * ratio
                else:
                    # S_recent not found or zero: use pure seasonal naive
                    prediction = S_target
            else:
                # Long-lag: pure seasonal naive
                prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            # Months: target_month-1, target_month, target_month+1 (with wrapping)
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
