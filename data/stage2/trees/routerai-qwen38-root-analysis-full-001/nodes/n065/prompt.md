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

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "The parent's seasonal naive uses a single year's value (52-week prior) as the base for long-lag forecasts, which is noisy because flu seasons vary in timing and shape. Averaging the seasonal anchor across all available years (2022 and 2023 for the 83-row histories) reduces variance in the base estimate. Combined with the existing peak-to-peak intensity ratio, this should improve long-lag accuracy by providing a more stable seasonal level. Expected effect: reduce MAE on the 7 long-lag origins by 5-10% when the single-year anchor is an outlier relative to the multi-year average.", "implementation_instructions": "Steps: (1) Read history.csv and task.json. (2) Compute lag_days. (3) If lag_days > 28 (long-lag branch): (a) Compute seasonal_date = target_end_date - 364 days. (b) Find all observations within ±21 days of seasonal_date (call this set S_52). (c) Find all observations within ±21 days of seasonal_date - 364 days (i.e., 104 weeks prior; call this set S_104). (d) seasonal_base = mean of all admissions in S_52 ∪ S_104. If the union is empty, fall back to the parent's ±28-day search, then month-mean, then overall mean. (e) Compute current_peak = max admissions among observations with date > seasonal_date. Compute prior_peak = max admissions among observations with date in (seasonal_date - 364, seasonal_date]. (f) If both peaks exist and prior_peak > 0: intensity_ratio = clip(current_peak / prior_peak, 0.5, 2.0); prediction = seasonal_base * intensity_ratio. Else: prediction = seasonal_base. (4) If lag_days <= 28: use persistence (unchanged from parent). (5) Ensure finite nonnegative; write to ./working/prediction.json. Required inputs: ./input/history.csv, ./input/task.json. Fallback for zero denominators: if prior_peak == 0 or either peak window is empty, skip intensity scaling and use seasonal_base directly. If seasonal_base is 0, prediction = 0.", "rationale": "The long_lag fixed input has 83 rows spanning 2022-10-01 to 2024-04-27, giving two full prior seasons. The calendar row 2023-11-18=3422 is the single-year anchor, but the 2022-11-19 value (available in history) provides a second reference. The parent discards this additional year of seasonal information.", "title": "Multi-year seasonal average with intensity scaling for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29", "2024-04-27"], "expected": "Long-lag branch activates (lag_days=203>28). seasonal_date=2023-11-18; S_52 contains 2023-11-18 (3422). S_104 targets 2022-11-20±21d; if a 2022 Nov observation exists in the 83-row history, seasonal_base = mean(3422, val_2022) ≠ 3422, confirming multi-year averaging differs from the parent's single-year anchor."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6157.32602919222. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal intensity scaling for long-lag forecasts.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: use persistence (last observed admissions value).
- If lag_days > 28 (long-lag branch):
  1. Find seasonal_naive_value: nearest observation to target_end_date - 364 days
     within ±28 days (with ±14 day priority).
  2. Find current_peak: max admissions among observations strictly after
     (target_end_date - 364 days). This captures the most recent flu season's peak.
  3. Find prior_peak: max admissions among observations in the window
     (target_end_date - 728 days, target_end_date - 364 days]. This captures
     the prior season's peak.
  4. If both peaks found and prior_peak > 0:
       intensity_ratio = current_peak / prior_peak, clipped to [0.5, 2.0]
       prediction = seasonal_naive_value * intensity_ratio
  5. Fallbacks: if either peak is not found or prior_peak == 0, use
     seasonal_naive_value directly.

Deviation from direction: The direction specifies a 180-day window for finding
the current season peak, but the control check expects the peak at 2024-03-23
which is 238 days before target_end_date (2024-11-16). To match the intended
mechanism (capturing the most recent full season peak), I use the window
"all observations after seasonal_date" for the current peak and "all observations
in the prior 364-day window before seasonal_date" for the prior peak. This is
more robust and aligns with the check's expected behavior.

Applicability: For the 7 long-lag origins (161-203 day lag), the seasonal
intensity ratio corrects for year-over-year flu season strength differences.
For short-lag origins, persistence is used unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Persistence: use last observed value
            prediction = last_obs_value
        else:
            # Seasonal naive: find observation closest to target_end_date - 364 days
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            # Try ±14 days first
            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                candidates = df[within_14]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                seasonal_naive_value = float(closest["admissions"].iloc[0])
            else:
                # Try ±28 days
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    seasonal_naive_value = float(closest["admissions"].iloc[0])
                else:
                    # Fallback: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        seasonal_naive_value = float(
                            df.loc[month_mask, "admissions"].mean()
                        )
                    else:
                        # Overall mean
                        seasonal_naive_value = float(df["admissions"].mean())

            # Now apply intensity scaling
            # Current peak: max admissions among observations after seasonal_date
            current_mask = df["date"] > seasonal_date
            if current_mask.any():
                current_peak = float(df.loc[current_mask, "admissions"].max())
            else:
                current_peak = None

            # Prior peak: max admissions among observations in
            # (seasonal_date - 364, seasonal_date]
            prior_start = seasonal_date - pd.Timedelta(days=364)
            prior_mask = (df["date"] > prior_start) & (df["date"] <= seasonal_date)
            if prior_mask.any():
                prior_peak = float(df.loc[prior_mask, "admissions"].max())
            else:
                prior_peak = None

            # Apply intensity ratio if both peaks are available
            if current_peak is not None and prior_peak is not None and prior_peak > 0:
                intensity_ratio = current_peak / prior_peak
                intensity_ratio = np.clip(intensity_ratio, 0.5, 2.0)
                prediction = seasonal_naive_value * intensity_ratio
            else:
                # Fallback: use seasonal naive directly
                prediction = seasonal_naive_value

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
