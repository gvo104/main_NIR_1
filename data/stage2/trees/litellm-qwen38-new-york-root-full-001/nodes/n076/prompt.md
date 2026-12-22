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

sample_id: n076. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d000", "hypothesis": "For 161-203 day lags, the parent assumes this spring's peak intensity relative to last spring predicts November level. That assumption is weaker than same-calendar recurrence when no current-season weeks near the target exist; dropping the peak multiplier should reduce stale-origin MAE and overall MAE.", "implementation_instructions": "Keep the parent interface. Read task.json and history.csv; filter to date <= issue_date, sort by date, and compute last_obs_date and days_to_target = target_end_date - last_obs_date. If days_to_target > 84, replace the parent's stale branch: set target_prior_date = target_end_date - 364 days, find the nearest history date within 7 days (ties use the later date), and forecast that admissions value. Do not compute current_peak, prior_peak, or intensity_ratio. Fallbacks: if history is empty write 0; if no date matches within 7 days, write last_observed_value; if last_observed_value is missing or nonfinite, write 0; finally clamp to finite nonnegative. For days_to_target <= 84, keep the parent fresh branch unchanged. Deterministic and linear time.", "rationale": "Ancestor MAE rose from 423.72 at n017 to 471.26 at n037, and the added stale operation was peak-ratio scaling; seven validation origins have 161-203 day lags.", "title": "Stale prior-year anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "days_to_target = 203, so stale branch is used; nearest prior-year target is 2023-11-18 with 123, so prediction is 123."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 471.2629466335048. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Peak-ratio seasonal scaling for stale origins with fresh-lag multi-week intensity ratio.

Mechanism:
- Fresh branch (days_to_target <= 84): Uses the parent's multi-week intensity ratio method.
  For each of the last 4 history rows, finds the prior-year counterpart and computes ratio.
  The smoothed (median) ratio is applied to the prior-year target value.

- Stale branch (days_to_target > 84): Uses peak-ratio seasonal scaling.
  a) Current season window: last 30 weeks of history (or all if fewer).
  b) Prior season window: the 30 weeks immediately before the current season window
     (i.e., roughly one year earlier). If fewer than 30 rows are available before the
     current window, uses whatever is available.
  c) intensity_ratio = current_peak / prior_peak, clipped to [0.2, 5.0].
  d) target_prior = nearest value within 7 days of target_end_date - 364d.
  e) prediction = intensity_ratio * target_prior.
  Fallbacks: if prior_peak is 0 or None, use target_prior directly.
  If target_prior is None, use last_observed_value.
  If current season window has fewer than 4 rows, fall back to persistence.

Applicability: Requires at least 2 years of history for prior-year matching in the fresh
branch. The stale branch requires at least 4 rows in the current season window and a
non-empty prior season window for the peak ratio; otherwise falls back gracefully.

Deviation: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_date_value(history_dates, history_values, target_date, tolerance_days=7):
    """Find the value in history closest to target_date within tolerance_days.
    Returns None if no match found."""
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = diffs[mask].idxmin()
        return float(history_values.loc[idx])
    return None


def write_prediction(prediction):
    """Clamp to nonnegative finite and write to output file."""
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_observed_value = float(history["admissions"].iloc[-1])

    days_to_target = (target_end_date - last_obs_date).days

    # Stale data branch: if last observation is more than 84 days before target
    if days_to_target > 84:
        n = len(history)

        # Current season window: last 30 weeks (or all if fewer)
        current_window_size = min(30, n)
        current_window = history.iloc[-current_window_size:]

        # Check if current season window has enough rows
        if len(current_window) < 4:
            # Fall back to persistence
            write_prediction(last_observed_value)
            return

        # Prior season window: 30 weeks immediately before the current season window
        prior_end = n - current_window_size
        prior_start = max(0, prior_end - 30)

        prior_window = history.iloc[prior_start:prior_end]

        if len(prior_window) < 1:
            # Not enough history for prior season window, fall back to persistence
            write_prediction(last_observed_value)
            return

        current_peak = float(current_window["admissions"].max())
        prior_peak = float(prior_window["admissions"].max())

        # Find target_prior: nearest value within 7 days of target_end_date - 364d
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = nearest_date_value(
            history["date"], history["admissions"], target_prior_date
        )

        if target_prior is None:
            # Fallback to last observed value
            write_prediction(last_observed_value)
            return

        if prior_peak > 0:
            intensity_ratio = current_peak / prior_peak
            intensity_ratio = float(np.clip(intensity_ratio, 0.2, 5.0))
            prediction = intensity_ratio * target_prior
        else:
            # prior_peak is 0, use target_prior directly
            prediction = target_prior

        write_prediction(prediction)
        return

    # Fresh branch: collect last up to 4 history rows
    n_recent = min(4, len(history))
    recent = history.iloc[-n_recent:]

    # For each recent row, find prior-year counterpart and compute ratio
    valid_ratios = []
    for i in range(len(recent)):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])
        prior_date = d - pd.Timedelta(days=364)
        prior_val = nearest_date_value(
            history["date"], history["admissions"], prior_date
        )
        if prior_val is not None and prior_val > 0:
            ratio_i = v / prior_val
            valid_ratios.append((d, ratio_i))

    # If no valid ratios, fall back to persistence
    if not valid_ratios:
        write_prediction(last_observed_value)
        return

    # Compute smoothed ratio
    if len(valid_ratios) >= 2:
        smoothed_ratio = float(np.median([r for _, r in valid_ratios]))
    else:
        smoothed_ratio = valid_ratios[-1][1]

    # Clip ratio to [0.1, 10]
    smoothed_ratio = float(np.clip(smoothed_ratio, 0.1, 10.0))

    # Find target_prior
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_date_value(
        history["date"], history["admissions"], target_prior_date
    )

    if target_prior is None:
        prediction = last_observed_value
    else:
        prediction = smoothed_ratio * target_prior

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
