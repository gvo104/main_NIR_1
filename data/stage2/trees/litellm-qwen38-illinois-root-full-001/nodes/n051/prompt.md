# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "Averaging the same calendar-week value across all available prior years reduces single-year noise in the annual analogue, improving the 7 long-lag origins (161–203 day gaps) where a single point estimate is most vulnerable to seasonal variability.", "implementation_instructions": "Read task.json for target_end_date and history.csv for date,admissions. Sort by date. If history is empty, write forecast 0.0 and exit. Compute last_observed_date and last_value. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28: forecast = last_value (pure persistence). If lag_days > 28: for k = 1, 2, 3: set anchor_k = target_end_date - 364*k days. For each anchor_k, find the observation in history closest to anchor_k within ±7 days (tie-break: earlier date). Collect all found values into a list. If the list is non-empty: forecast = mean of the list. If the list is empty (no observations found in any prior year within ±7 days): expand window to ±14 days and retry; if still empty, fall back to the overall median of all admissions. Clamp forecast to max(0.0, forecast). Write {\"prediction\": forecast} to ./working/prediction.json. No learned components. Fallback for zero observations in all prior-year windows: overall median of history.", "rationale": "The long_lag case has 83 rows spanning 2022-10-01 through 2024-04-27, providing both 2022 and 2023 November observations. The parent uses only the single closest 2023 point (2023-11-18 = 72); averaging with the corresponding 2022 value would smooth idiosyncratic seasonal variation and provide a more stable level estimate for the 4–7 month horizon.", "title": "Multi-year seasonal average for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Forecast equals the mean of all observations within ±7 days of 2023-11-17 and 2022-11-18; the 2023-11-18 value of 72 is one component, and the 2022 same-position value (if present in history) is the other."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 277.3457582187247. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Shrink short-lag seasonal ratio toward persistence for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch):
  - persistence = last observed admissions
  - seasonal_target: observation closest to (target_end_date - 364 days) within ±14 days
  - seasonal_last: observation closest to (last_observed_date - 364 days) within ±14 days
  - Tie-break: earlier date wins.
  - If either is missing or seasonal_last == 0, forecast = persistence.
  - Otherwise:
    ratio = seasonal_target / seasonal_last
    dist_t = abs(seasonal_target_date - anchor_target) in days
    dist_l = abs(seasonal_last_date - anchor_last) in days
    proximity = max(0.01, 1 - min(dist_t, dist_l) / 14)
    trust = seasonal_last / (seasonal_last + 50) * proximity
    multiplier = 1 + trust * (ratio - 1)
    forecast = persistence * multiplier
  - The shrinkage toward 1 (i.e., toward persistence) reduces overconfidence
    when the prior-year denominator is small.
- If lag_days > 28 (long-lag branch): annual analogue logic with fallbacks.

Clamp to max(0, forecast). If history is empty, forecast = 0.0.
"""

import json
import os
import pandas as pd


def find_closest(df, anchor, window_days=14):
    """Find the observation closest to anchor within window_days.
    Returns (value, date) or (None, None) if no match.
    Tie-break: earlier date wins.
    """
    date_diffs = (df["date"] - anchor).abs()
    mask = date_diffs <= pd.Timedelta(days=window_days)
    if not mask.any():
        return None, None
    candidates = df[mask]
    # Use idxmin on absolute difference; for ties, idxmin returns the first (earliest date)
    # since df is sorted by date
    closest_idx = (candidates["date"] - anchor).abs().idxmin()
    return float(df.loc[closest_idx, "admissions"]), df.loc[closest_idx, "date"]


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: shrunk seasonal ratio adjustment
            persistence = last_value

            anchor_target = target_end_date - pd.Timedelta(days=364)
            anchor_last = last_observed_date - pd.Timedelta(days=364)

            seasonal_target, target_date = find_closest(
                df, anchor_target, window_days=14
            )
            seasonal_last, last_date = find_closest(df, anchor_last, window_days=14)

            if seasonal_target is None or seasonal_last is None or seasonal_last == 0:
                forecast = persistence
            else:
                ratio = seasonal_target / seasonal_last
                dist_t = abs((target_date - anchor_target).days)
                dist_l = abs((last_date - anchor_last).days)
                proximity = max(0.01, 1.0 - min(dist_t, dist_l) / 14.0)
                trust = (seasonal_last / (seasonal_last + 50.0)) * proximity
                multiplier = 1.0 + trust * (ratio - 1.0)
                forecast = persistence * multiplier
        else:
            # Long-lag branch: annual analogue logic
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
