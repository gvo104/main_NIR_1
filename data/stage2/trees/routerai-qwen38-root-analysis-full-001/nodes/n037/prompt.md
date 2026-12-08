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

sample_id: n037. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "A single observation's ratio is noisy, especially during the steep decline phase where week-to-week values change rapidly. Averaging the ratio over the last 6 observations smooths this noise and produces a more stable season-intensity estimate, reducing variance in long-lag predictions where the last observation is already 23+ weeks before the target.", "implementation_instructions": "Read history.csv and task.json. Compute h = (target_end_date - last_obs_date).days/7. Compute S_target via nearest-observation search at target_end_date - 364 days (±14 then ±28). If h <= 4: use single-observation ratio (last_obs / its S_recent, clipped [0.5, 2.0]) × S_target, same as n007. If h > 4: take the last K = min(6, len(df)) rows. For each row i, find its seasonal reference S_i via nearest-observation search at date_i - 364 days (±14 then ±28). Compute ratio_i = admissions_i / S_i for each row where S_i is found and > 0. If at least 2 valid ratios exist: mean_ratio = mean(ratios), clipped to [0.5, 2.0]; prediction = S_target * mean_ratio. If fewer than 2 valid ratios: fall back to single last-obs ratio (clipped [0.5, 2.0]) × S_target. If S_target not found or zero: fall back to mean of observations in target_month ± 1 month; if empty, overall mean. Ensure finite nonnegative.", "rationale": "For the long_lag fixed input, the last 6 observations (5911, 5445, 4951, 3957, 2860, 2337) are in rapid decline. Using only the last value (2337/909≈2.57) captures the tail, but earlier values in the same window would have higher ratios against their (lower) seasonal references. The mean ratio over 6 weeks is less sensitive to any single week's anomaly and better represents the overall season-intensity shift.", "title": "Multi-week mean seasonal ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2023-11-18"], "expected": "Enters h>4 branch. Uses last 6 rows. Each row's 364-day-prior reference is searched. With ≥2 valid ratios, computes mean_ratio clipped to [0.5,2.0], multiplies by S_target=3422. Prediction is in range [1711, 6844]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7024.4013908167735. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Season-peak intensity ratio for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference for the target week (target_end_date - 364 days) using
  nearest-observation search (±14 then ±28 days).
- For short-lag origins (h <= 4 weeks): uses the parent's ratio-of-last-obs-to-its-own
  seasonal reference, clamped to [0.5, 2.0], multiplied by S_target.
- For long-lag origins (h > 4 weeks): computes a season-peak intensity ratio.
  The most recent season window is the last 26 weeks (182 days) of data ending at the
  last observation date. The prior season window is the 26 weeks immediately before.
  The ratio of peak admissions in the recent window to peak in the prior window,
  clipped to [0.3, 3.0], is multiplied by S_target. This captures whether the current
  flu season is running stronger or weaker overall, which is informative even when
  the last observation is months away from the target.

Applicability:
- Best for origins where the last observation is more than 4 weeks before the target
  and both the recent and prior season windows have sufficient data.
- For short-lag origins, behaves identically to the parent.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If S_target still not found or is zero, use mean of observations in same month ± 1 month.
3. If that subset is empty, use overall mean.
4. If prior season window has < 4 observations, extend backward by 26-week increments
   until at least 4 are found or data is exhausted.
5. If peak_prior is 0 or not found, fall back to pure S_target.
6. If recent window is empty, fall back to pure S_target.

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
                # Short-lag: parent's ratio adjustment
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
                # Long-lag: season-peak intensity ratio
                # (1) Most recent season window: last 26 weeks ending at last_obs_date
                recent_start = last_obs_date - pd.Timedelta(days=182)
                recent_mask = (df["date"] > recent_start) & (
                    df["date"] <= last_obs_date
                )
                recent_window = df[recent_mask]

                # (2) Prior season window: 26 weeks immediately before the most recent
                prior_end = last_obs_date - pd.Timedelta(days=182)
                prior_start = last_obs_date - pd.Timedelta(days=364)
                prior_mask = (df["date"] > prior_start) & (df["date"] <= prior_end)
                prior_window = df[prior_mask]

                # If prior window has fewer than 4 observations, extend backward
                if len(prior_window) < 4:
                    extended_start = prior_start
                    while len(prior_window) < 4:
                        extended_start = extended_start - pd.Timedelta(days=182)
                        prior_mask = (df["date"] > extended_start) & (
                            df["date"] <= prior_end
                        )
                        prior_window = df[prior_mask]
                        if extended_start <= df["date"].iloc[0]:
                            break

                # Compute peaks
                if len(recent_window) > 0:
                    peak_recent = float(recent_window["admissions"].max())
                else:
                    peak_recent = 0.0

                if len(prior_window) > 0:
                    peak_prior = float(prior_window["admissions"].max())
                else:
                    peak_prior = 0.0

                # (3) Compute season ratio
                if peak_prior > 0 and peak_recent > 0:
                    season_ratio = peak_recent / peak_prior
                    season_ratio = float(np.clip(season_ratio, 0.3, 3.0))
                    prediction = S_target * season_ratio
                else:
                    # Fallback: pure S_target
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
