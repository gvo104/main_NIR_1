# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n073. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d001", "hypothesis": "For the 7 long-lag origins, the parent's ±14-day window average around the prior-year target date ignores the overall intensity relationship between the completed current season and the prior season. The ratio of the current season's peak to the prior season's peak captures a shared intensity factor (viral strain, population immunity) that should also apply to the upcoming season's start. Scaling the prior-year target value by this peak ratio should reduce MAE on long-lag origins compared to the parent's window average (n035 MAE 336.22 vs n016's single-point 334.04).", "implementation_instructions": "1. Load history and task.json. 2. For the stale branch (days_to_target > 84): a) Identify the current season: find the most recent local minimum (trough) in the last 40 weeks of history; the current season is all rows after that trough. b) Identify the prior season: find the trough approximately 52 weeks before the current season's start; the prior season is rows between that prior trough and the current season's trough. c) Compute current_peak = max admissions in the current season. d) Compute prior_peak = max admissions in the prior season. e) If prior_peak > 0: peak_ratio = current_peak / prior_peak, clipped to [0.3, 3.0]. f) Find target_prior = nearest history value within 7 days of (target_end_date - 364). If not found within 7 days, widen to 14 days. If still not found, use the window mean (parent fallback). g) prediction = peak_ratio * target_prior. h) Fallback: if seasons cannot be identified (fewer than 4 weeks in either season) or prior_peak == 0, use the parent's window_mean logic as fallback. 3. For the short-lag branch (days_to_target <= 84), keep the parent's ratio logic unchanged. 4. Clamp prediction to nonnegative finite. Write to ./working/prediction.json.", "rationale": "In the long_lag case, the current season peaked around 411 (2024-04-06) while the prior year's same-period value was 37 (2023-04-29), indicating the current season was substantially stronger. The prior-year target value is 123 (2023-11-18). If the next season inherits a similar intensity ratio, the true value should be well above 123, which the parent's window average (around 123) would understate.", "title": "Season-peak-ratio calibration for stale branch", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-06", "2024-04-13", "2024-04-20"], "expected": "Prediction equals peak_ratio × 123 (prior-year value at 2023-11-18), where peak_ratio = current_season_peak / prior_season_peak clipped to [0.3, 3.0]. Since current season peak (≥411) far exceeds the prior season's April value (37), peak_ratio > 1 and prediction > 123."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 336.2227108005057. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Window-averaged prior-year analogue for long-lag weekly NY influenza hospital admissions.

Mechanism: When the last released observation is more than 84 days before
target_end_date (stale branch), instead of using a single nearest prior-year
point, we average all history rows whose dates fall within ±14 days of
target_end_date - 364 days. This reduces sensitivity to a single week's value
and gives a more stable seasonal level for the 7 long-lag origins.

For origins with days_to_target <= 84, we use the parent's ratio-adjusted
seasonal forecast (ratio of last observed value to its prior-year analogue,
applied to the target's prior-year analogue).

Applicability: Requires at least one prior-year observation within ±14 days
of target_end_date - 364 days for the stale branch. Falls back to nearest
7-day window, then to last observed value if no rows exist.

Deviation: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(history, target_date, window_days=7):
    """Return the admissions value of the closest history date within window_days, or None."""
    diff = (history["date"] - target_date).abs()
    mask = diff <= pd.Timedelta(days=window_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(history.loc[closest_idx, "admissions"])


def window_mean(history, target_date, window_days=14):
    """Return the mean of admissions for all history dates within ±window_days of target_date, or None."""
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (history["date"] >= lower) & (history["date"] <= upper)
    if not mask.any():
        return None
    return float(history.loc[mask, "admissions"].mean())


def write_prediction(prediction):
    """Clamp to nonnegative finite and write prediction.json."""
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_value = float(history["admissions"].iloc[-1])

    days_to_target = (target_end_date - last_obs_date).days

    # Compute target_prior_date
    target_prior_date = target_end_date - pd.Timedelta(days=364)

    if days_to_target > 84:
        # Stale branch: use window-averaged prior-year analogue
        window_avg = window_mean(history, target_prior_date, window_days=14)
        if window_avg is not None:
            prediction = window_avg
        else:
            # Fallback: nearest 7-day window
            target_prior = nearest_value(history, target_prior_date, window_days=7)
            if target_prior is not None:
                prediction = target_prior
            else:
                prediction = last_value
    else:
        # Ratio branch (parent logic)
        base_prior_date = last_obs_date - pd.Timedelta(days=364)
        base_prior = nearest_value(history, base_prior_date, window_days=7)
        target_prior = nearest_value(history, target_prior_date, window_days=7)

        if base_prior is None or base_prior == 0 or target_prior is None:
            prediction = last_value
        else:
            ratio = last_value / base_prior
            ratio = float(np.clip(ratio, 0.1, 10.0))
            prediction = ratio * target_prior

    write_prediction(prediction)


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
