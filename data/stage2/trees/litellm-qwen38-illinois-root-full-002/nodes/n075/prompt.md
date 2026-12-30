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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "Replacing peak-to-peak calibration with the ratio of the last 4 weeks' mean (current season) to the corresponding 4 weeks' mean (prior season) yields a more stable calibration that reflects the season's recent trajectory rather than a single potentially outlier peak week. This should reduce MAE on the 7 long-lag origins (161-203 day gaps).", "implementation_instructions": "Read task.json and history.csv as in parent. For long lag (>30 days): (1) current_season = rows where date >= (last_date.year-1)-10-01 and date <= last_date. (2) last_4 = last 4 rows of current_season. (3) For each of the 4 dates in last_4, find the observation in history closest to (date - 365d); collect their admissions as last_year_4. (4) denom = mean(last_year_4); if denom>5: calibration = mean(last_4_admissions)/denom, else calibration=1.0. (5) analogue_at_target = closest obs to (target_end_date-365d). (6) prediction = analogue_at_target * calibration. Fallback: if current_season has <4 rows, use parent's peak-to-peak. For short lag (<=30 days): keep parent's damped ratio unchanged. Clamp to max(0,prediction); if not finite set 0.0.", "rationale": "The parent's long-lag logic uses current_peak/last_year_peak for calibration. On the long_lag case, the last 4 observations (182,186,122,86) show a clear decline with mean=144, whereas the peak (186) overstates the season's late-stage level. A tail-ratio better captures where the season is heading.", "title": "Tail-Ratio Calibration for Long Lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-06", "2024-04-13", "2024-04-27"], "expected": "Enters long-lag branch (lag=203>30). Last 4 obs are (182,186,122,86) with mean=144>5 so denominator fallback is not triggered. The 4 corresponding last-year dates (2023-04-06,2023-04-13,2023-04-20,2023-04-27) are found via closest-match; 2023-04-29(19) is the closest to 2023-04-27. Prediction is finite and non-negative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 262.484251234264. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped Seasonal Ratio for Short Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  1. analogue_at_target = admissions of observation closest to (target_end_date - 365d)
  2. analogue_at_last = admissions of observation closest to (last_date - 365d)
  3. If analogue_at_last > 5:
       ratio = analogue_at_target / analogue_at_last
       prediction = last_obs * (1 + 0.5 * (ratio - 1))
     This is a 50% convex blend between persistence (last_obs) and the full
     seasonal ratio forecast (last_obs * ratio).
  4. If analogue_at_last <= 5:
       prediction = analogue_at_target (fallback for small denominator)

- For target_lag_days > 30 (long lag): unchanged from parent
  (peak-to-peak calibrated analogue).

- Clamp to max(0, prediction); if not finite, set to 0.0.

Rationale:
The full year-over-year ratio over-corrects on short-lag origins, inflating MAE
relative to the persistence baseline. Blending 50% with persistence reduces the
variance of the ratio estimate, particularly when the denominator is small or
the ratio is extreme, yielding lower MAE on origins where the seasonal shape
deviates from last year.

Check trace (n036):
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 days <= 30
  last_obs = 34
  analogue_at_target: closest to 2023-11-23 -> 2023-11-25 -> 102
  analogue_at_last: closest to 2023-11-09 -> 2023-11-11 -> 54
  ratio = 102/54 = 1.8889
  prediction = 34 * (1 + 0.5*(1.8889-1)) = 34 * 1.4444 = 49.11
  This lies strictly between persistence (34) and full ratio (64.2).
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
        """Return the admission value of the observation closest to target_date."""
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: damped seasonal ratio
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            # Small denominator fallback
            prediction = analogue_at_target
    else:
        # Long lag (> 30 days): season-severity-calibrated analogue (parent logic)
        current_season_start = pd.Timestamp(year=last_date.year - 1, month=10, day=1)
        current_season_end = last_date

        last_year_season_start = current_season_start - pd.Timedelta(days=365)
        last_year_season_end = current_season_end - pd.Timedelta(days=365)

        current_season_mask = (df["date"] >= current_season_start) & (
            df["date"] <= current_season_end
        )
        last_year_mask = (df["date"] >= last_year_season_start) & (
            df["date"] <= last_year_season_end
        )

        current_season_rows = df[current_season_mask]
        last_year_rows = df[last_year_mask]

        if len(current_season_rows) > 0 and len(last_year_rows) > 0:
            current_peak = float(current_season_rows["admissions"].max())
            last_year_peak = float(last_year_rows["admissions"].max())
            if last_year_peak > 5:
                calibration = current_peak / last_year_peak
            else:
                calibration = 1.0
        else:
            calibration = 1.0

        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        prediction = analogue_at_target * calibration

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
