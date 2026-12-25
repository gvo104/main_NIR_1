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

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "When this year's epidemic tracks below last year's level at the same calendar position (intensity < 1), the parent's 50/50 blend with the raw seasonal target over-predicts. Replacing the blend with a pure multiplicative intensity scaling (target_value × last_obs/base_value) removes the upward bias toward last year's absolute level, reducing MAE on the 28 short-lag origins that dominate the score.", "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv (parse date column). Sort by date.\n2. Compute gap_days = (target_end_date - last_date).days.\n3. If gap_days <= 21 (short lag):\n   a. last_obs = float(df['admissions'].iloc[-1]).\n   b. target_analogue_date = target_end_date - 364 days. Find the row in df closest to target_analogue_date within 21 days (ties → earlier date). Call its value target_value.\n   c. If target_value is None: forecast = last_obs.\n   d. Else: base_analogue_date = last_date - 364 days. Find the row closest to base_analogue_date within 21 days (ties → earlier). Call its value base_value.\n   e. If base_value is None or base_value <= 0: forecast = target_value.\n   f. Else: intensity = last_obs / base_value. forecast = target_value * float(np.clip(intensity, 0.3, 3.0)).\n4. For 21 < gap_days <= 60, 60 < gap_days <= 100, and gap_days > 100: keep the parent's existing logic unchanged (50/50, 80/20, 90/10 blends respectively, with fallback to recent_mean when seasonal analogue is None).\n5. Clip forecast to max(0, forecast). If not finite, set to 0.0.\n6. Write {\"prediction\": float(forecast)} to ./working/prediction.json.\nFallback: if history is empty, write 0.0. If any division denominator is zero or the analogue lookup returns None, use the documented fallbacks above.", "rationale": "The parent (n035, MAE 344.4) regressed from n007 (MAE 306.7) after changing long-lag weights, suggesting the additive level-blend mechanism is suboptimal. For short lags the parent computes 0.5*(last_obs*ratio) + 0.5*target_value, which algebraically equals target_value*(1+intensity)/2 — a shrinkage of the intensity toward 1.0. When the current season is genuinely weaker (as in the short_lag case where last_obs=55 vs base_value=88, intensity≈0.625), this shrinkage biases the forecast upward from 111 to 145.", "title": "Intensity-scaled seasonal for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Enters gap<=21 branch. last_obs=55, target_value=178 (2023-11-25), base_value=88 (2023-11-11). intensity=55/88=0.625. forecast=178*0.625=111.25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 344.40454154599416. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Heavier seasonal analogue weight for long lags in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21 (short lag):
  - last = last admissions value
  - target_value = admissions at the row closest to (target_end_date - 364d) within 21 days (ties → earlier)
  - base_value = admissions at the row closest to (last_date - 364d) within 21 days (ties → earlier)
  - If target_value is None: forecast = last
  - Else if base_value is None or base_value <= 0: forecast = 0.5*last + 0.5*target_value
  - Else: ratio = target_value / base_value; bounded = clip(ratio, 0.5, 3.0)
    forecast = 0.5 * (last * bounded) + 0.5 * target_value
- If 21 < gap_days <= 60 (medium lag):
  - 50/50 blend of mean of last 3 and seasonal analogue
- If 60 < gap_days <= 100:
  - 80/20 blend favoring seasonal analogue over mean of last 3
- If gap_days > 100 (long lag):
  - 90/10 blend favoring seasonal analogue over mean of last 3
- If seasonal_analogue_target is None in medium/long branches: forecast = mean(last 3)
- All forecasts clipped to nonnegative, NaN → 0.

Rationale: For gaps exceeding 100 days, recent observations come from a completely different
season (e.g., spring peak vs. fall target), making them a poor level estimator. Increasing
the seasonal analogue weight from 0.7 to 0.9 reduces the influence of the irrelevant recent
mean and anchors the forecast to the prior-year same-period level. For the intermediate band
(60-100 days), a moderate increase to 0.8 provides a smooth transition.
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest(df, target_date, max_days=21):
    """Find the row in df closest to target_date within max_days. Ties → earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None
    # Get all rows within max_days
    candidates = df[diffs <= pd.Timedelta(days=max_days)]
    # Among candidates, find the minimum absolute difference
    cand_diffs = (candidates["date"] - target_date).abs()
    min_cand_diff = cand_diffs.min()
    # Among those with minimum absolute diff, pick the earliest date
    tied = candidates[cand_diffs == min_cand_diff]
    earliest_idx = tied["date"].idxmin()
    return float(df.loc[earliest_idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Find seasonal analogue target
    analogue_date = target_end_date - pd.Timedelta(days=364)
    diffs = (df["date"] - analogue_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]

    if min_diff <= pd.Timedelta(days=21):
        seasonal_analogue_target = float(df["admissions"].iloc[idx])
    else:
        seasonal_analogue_target = None

    # Branch based on gap_days
    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])

        # target_value: closest to (target_end_date - 364d) within 21d, ties → earlier
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        target_value = find_closest(df, target_analogue_date, max_days=21)

        if target_value is None:
            forecast = last_obs
        else:
            # base_value: closest to (last_date - 364d) within 21d, ties → earlier
            base_analogue_date = last_date - pd.Timedelta(days=364)
            base_value = find_closest(df, base_analogue_date, max_days=21)

            if base_value is None or base_value <= 0:
                forecast = 0.5 * last_obs + 0.5 * target_value
            else:
                ratio = target_value / base_value
                bounded = float(np.clip(ratio, 0.5, 3.0))
                forecast = 0.5 * (last_obs * bounded) + 0.5 * target_value
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    elif gap_days <= 100:
        # Medium-long lag: 80/20 blend favoring seasonal analogue
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.8 * seasonal_analogue_target + 0.2 * recent_mean
        else:
            forecast = recent_mean
    else:
        # Long lag (>100 days): 90/10 blend favoring seasonal analogue
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.9 * seasonal_analogue_target + 0.1 * recent_mean
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
