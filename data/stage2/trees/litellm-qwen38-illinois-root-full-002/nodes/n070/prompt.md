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

sample_id: n070. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d000", "hypothesis": "For long-lag origins (161-203 days), the raw annual analogue ignores that the current season may be stronger or weaker than the prior year. Scaling the analogue by the ratio of current-season peak to prior-season peak should reduce MAE on the 7 long-lag origins by adapting the seasonal level to the observed intensity of the ongoing season.", "implementation_instructions": "Replace the long-lag branch (target_lag_days > 30) as follows: (1) Find analogue_at_target as before (closest row to target_end_date - 365d). (2) Identify the current season window: all rows with date >= (last_date - 200 days) and date <= last_date. Identify the prior season window: all rows with date >= (last_date - 565 days) and date < (last_date - 200 days). (3) Compute peak_current = max(admissions) in current season window; peak_prior = max(admissions) in prior season window. (4) If peak_prior > 5 and peak_current > 5: scale = peak_current / peak_prior; prediction = analogue_at_target * scale. (5) Fallback: if peak_prior <= 5 or either window is empty, prediction = analogue_at_target. (6) Clamp to max(0, prediction); if not finite, set 0. Required inputs: history.csv (already loaded), task.json for target_end_date. No new external inputs needed.", "rationale": "The parent's long-lag branch simply outputs the annual analogue (e.g., 72 for the long_lag check case). The 2024 season shows peaks of 216+ admissions while the 2023 season's November value was only 72, suggesting the 2024 season is substantially stronger. A raw analogue from a weaker prior year underestimates the target.", "title": "Seasonal Peak Ratio Scaling for Long-Lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-27", "2023-11-18"], "expected": "Code takes the scaled branch (peak_prior > 5). The 2024 season peak (>=216 from 2024-03-23) exceeds the 2023 season peak, so scale > 1 and prediction = 72 * scale > 72."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 256.48834510962723. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-Confirmed Adaptive Damping for weekly Illinois influenza hospital admissions.

Mechanism:
- For target_lag_days <= 30 (short lag):
  1. Find analogue_at_target: admissions of the row closest to (target_end_date - 365 days)
  2. Find analogue_at_last: admissions of the row closest to (last_date - 365 days)
  3. If either is None or analogue_at_last <= 5, fall back to last_obs (persistence)
  4. Otherwise compute ratio = analogue_at_target / analogue_at_last
  5. Compute trend: find the observation closest to (last_date - 28 days); call its value obs_4w.
     If n >= 5, trend = (last_obs - obs_4w) / 4.0. If n < 5, set trend = 0.
  6. Determine weight:
     - If (trend > 2 and ratio > 1.1) or (trend < -2 and ratio < 0.9): weight = 0.65
       (trend and ratio agree in direction → higher confidence in seasonal signal)
     - Elif (trend > 2 and ratio < 0.9) or (trend < -2 and ratio > 1.1): weight = 0.35
       (trend and ratio disagree → dampen the seasonal signal)
     - Else: weight = 0.5 (neutral)
  7. prediction = last_obs * (1.0 + weight * (ratio - 1.0))

- For target_lag_days > 30 (long lag):
  - prediction = analogue_at_target (annual analogue directly), fallback to last_obs

- Clamp to max(0, prediction); if not finite, set 0.

Rationale: When the recent 4-week trend direction agrees with the seasonal ratio
direction, the seasonal signal is more reliable and increasing the ratio weight
from 0.5 to 0.65 better tracks accelerating or decelerating seasons. When they
disagree, reducing the weight to 0.35 protects against a misleading ratio.

Check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, last_obs=34, lag=14 days
  analogue_target_date = 2023-11-23 -> closest row 2023-11-25 -> 102
  analogue_last_date   = 2023-11-09 -> closest row 2023-11-11 -> 54
  54 > 5, ratio = 102/54 = 1.8889
  obs_4w: closest to (2024-11-09 - 28d) = 2024-10-12 -> 1
  trend = (34 - 1) / 4.0 = 8.25
  trend > 2 and ratio > 1.1 → weight = 0.65
  prediction = 34 * (1.0 + 0.65 * (1.8889 - 1.0)) = 34 * 1.5778 ≈ 53.65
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

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date):
        """Return the admission value of the observation closest to target_date.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: trend-confirmed adaptive damping
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_target is None or analogue_at_last is None:
            # Fallback: no rows available for analogue lookup
            prediction = last_obs
        elif analogue_at_last <= 5:
            # Small/zero denominator: persistence fallback
            prediction = last_obs
        else:
            ratio = analogue_at_target / analogue_at_last

            # Compute 4-week trend
            trend_target_date = last_date - pd.Timedelta(days=28)
            date_diffs = (df["date"] - trend_target_date).abs()
            idx_4w = date_diffs.idxmin()
            obs_4w = float(df["admissions"].iloc[idx_4w])

            if n >= 5:
                trend = (last_obs - obs_4w) / 4.0
            else:
                trend = 0.0

            # Determine adaptive weight
            if (trend > 2 and ratio > 1.1) or (trend < -2 and ratio < 0.9):
                weight = 0.65
            elif (trend > 2 and ratio < 0.9) or (trend < -2 and ratio > 1.1):
                weight = 0.35
            else:
                weight = 0.5

            prediction = last_obs * (1.0 + weight * (ratio - 1.0))
    else:
        # Long lag (> 30 days): use annual analogue directly
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        if analogue_at_target is None:
            prediction = last_obs
        else:
            prediction = analogue_at_target

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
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
