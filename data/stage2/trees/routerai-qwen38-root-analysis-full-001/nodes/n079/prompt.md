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

sample_id: n079. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d001", "hypothesis": "A single week's observation is noisy; averaging all observations within a ±14-day window around the same-season date reduces variance and should improve MAE across all 35 origins by smoothing out week-to-week fluctuations in the seasonal reference.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. Compute lag_days = (target_end_date - last_date).days. 3. For both branches, compute t52 = target_end_date - 364d. 4. Find ALL observations within ±14 days of t52 (window = [t52 - 14d, t52 + 14d]). Let this set be S. 5. If S is non-empty: y52 = mean(values in S). Then compute l52 = last_date - 364d, find all observations within ±14 days of l52, let set be L. If L is non-empty and mean(L) > 0: scale = clip(last_val / mean(L), 0.5, 2.0); pred = y52 * scale. Else: pred = y52. 6. If S is empty: pred = last_val (persistence fallback). 7. Clamp to max(0, pred). Write to ./working/prediction.json. Fallback: if history is empty, write 0.0. The window width is the same (14 days) for both short and long lead to keep the logic uniform.", "rationale": "In the short_lag case, the two calendar rows near t52=2023-11-25 are 2023-11-25 (4387) and 2023-11-11 (2776). A single-point reference picks one of these arbitrarily based on nearest-date, but their mean (3581.5) is more representative of the seasonal level and less sensitive to which specific week is selected.", "title": "Multi-week seasonal average for both branches", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "Short-lead branch taken (lag_days=14<=28). The seasonal reference y52 is the mean of observations in [2023-11-11, 2023-12-09], which includes 4387 and 2776, giving y52=3581.5. Prediction is 3581.5 multiplied by the clipped ratio, not a single point value."}}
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
Same-season reference for long-lead forecasts of weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Compute lag_days = (target_end_date - last_date).days.
  3. If lag_days <= 28 (short-lead branch):
     a. t52 = target_end_date - 364 days; l52 = last_date - 364 days.
     b. Find nearest observation to t52 (within 14 days) -> y52.
     c. Find nearest observation to l52 (within 14 days) -> ylead.
     d. If both exist and ylead > 0: scale = clip(last_val / ylead, 0.5, 2.0); pred = y52 * scale.
     e. Otherwise: pred = last_val.
  4. If lag_days > 28 (long-lead branch):
     a. t52 = target_end_date - 364 days.
     b. Find nearest observation to t52 within 21 days -> y52.
     c. If found: compute l52 = last_date - 364 days, find nearest observation to l52
        within 21 days -> ylead.
        If ylead exists and ylead > 0: scale = clip(last_val / ylead, 0.5, 2.0); pred = y52 * scale.
        If ylead not found or ylead <= 0: pred = y52.
     d. If y52 not found: pred = last_val (fallback to persistence).
  5. Clamp to max(0, prediction). Write to ./working/prediction.json.

Rationale: For long-lead origins (lag > 28 days), the parent falls back to persistence
(last_val), which uses a stale value from a potentially different season (e.g., April
value used for a November target). This direction uses the observation from the same
calendar period last year (target_end_date - 364d) as the seasonal base, optionally
ratio-adjusted by the current-to-prior-year level. This should substantially reduce
error on long-lead origins where the last observation is from a completely different
season.

Deviation note: The short-lead branch uses a 14-day search window (matching the parent)
while the long-lead branch uses a 21-day window (as specified in the direction), since
long-lead origins may have sparser data around the target-prior-year date.
"""

import json
import os
import math
import pandas as pd


def find_nearest(dates, values, target, max_days=21):
    """Find the value of the observation nearest to target date within max_days."""
    if len(dates) == 0:
        return None
    idx = dates.get_indexer([target], method="nearest")[0]
    if idx is not None and 0 <= idx < len(dates):
        diff = abs((dates[idx] - target).days)
        if diff <= max_days:
            return values[idx]
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]

    # Compute lag_days
    lag_days = (target_end_date - last_date).days

    # If lag_days is not finite or negative, use fallback
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)

    prediction = None

    if lag_days <= 28:
        # Short-lead branch: ratio-adjusted seasonal naive (same as parent)
        t52 = target_end_date - pd.Timedelta(days=364)
        l52 = last_date - pd.Timedelta(days=364)

        y52 = find_nearest(dates, values, t52, max_days=14)
        ylead = find_nearest(dates, values, l52, max_days=14)

        if y52 is not None and ylead is not None and ylead > 0:
            scale = last_val / ylead
            scale = max(0.5, min(2.0, scale))
            prediction = y52 * scale
        else:
            prediction = last_val
    else:
        # Long-lead branch: same-season reference
        t52 = target_end_date - pd.Timedelta(days=364)
        y52 = find_nearest(dates, values, t52, max_days=21)

        if y52 is not None:
            l52 = last_date - pd.Timedelta(days=364)
            ylead = find_nearest(dates, values, l52, max_days=21)

            if ylead is not None and ylead > 0:
                scale = last_val / ylead
                scale = max(0.5, min(2.0, scale))
                prediction = y52 * scale
            else:
                prediction = y52
        else:
            # Fallback to persistence if no seasonal reference available
            prediction = last_val

    # Clamp to non-negative finite value
    if prediction is None or not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    prediction = float(prediction)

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
