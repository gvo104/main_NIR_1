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

sample_id: n036. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d000", "hypothesis": "The parent's long-lag peak-ratio uses a 'prior window' that actually captures the off-season (May–Oct) rather than the prior flu season, inflating the ratio to the 3.0 clip and over-predicting November. Reverting to the n007 point-ratio (last_obs / its own 364-day-prior reference) for all origins compares the same seasonal phase across years and should reduce long-lag MAE while preserving short-lag performance.", "implementation_instructions": "Read history.csv and task.json. Compute h = (target_end_date - last_obs_date).days/7. Compute S_target via nearest-observation search at target_end_date - 364 days (±14 then ±28). For ALL origins (remove the h<=4 branch): compute S_recent via nearest-observation search at last_obs_date - 364 days (±14 then ±28). If S_recent found and >0: ratio = last_obs_value / S_recent, clipped to [0.5, 2.0]; prediction = S_target * ratio. If S_recent not found or zero: prediction = S_target. If S_target not found or zero: fall back to mean of observations in target_month ± 1 month; if empty, overall mean. Ensure finite nonnegative.", "rationale": "n007 scored MAE 6252.5 while n017 (this parent) scored 7024.4; the 7 long-lag origins account for the regression. For the long_lag fixed input, the parent's prior window (2023-05-01 to 2023-10-28) is the off-season with peak ~500, while the recent window peak is ~5911, yielding ratio 5911/500≈12 clipped to 3.0 and prediction 3422×3.0=10266—far above plausible November values. The point-ratio 2337/909≈2.57 (clipped to 2.0) gives 6844, a more calibrated estimate.", "title": "Uniform seasonal ratio for all origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Enters the uniform ratio branch (no h<=4 gate). S_recent found at 2023-04-29 (value 909). Ratio = 2337/909 ≈ 2.57, clipped to 2.0. Prediction = 3422 × 2.0 = 6844."}}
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
