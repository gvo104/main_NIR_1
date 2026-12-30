# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n070. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d000", "hypothesis": "At 14-day lag, weekly influenza admissions are affected by the current short-term trajectory and the prior-year seasonal peak. A fitted weekly seasonal state-space model can use all 111 short_lag rows, including the rise from 2024-10-19=135 to 2024-11-09=347, rather than only 2023-11-25=701 and one current/prior week. This should reduce repeated fallback or persistence predictions and lower MAE on short-lag origins when recent weeks and the prior seasonal shape are informative.", "implementation_instructions": "Replace the parent's isinstance scalar filter with pd.to_numeric(errors='coerce'); parse dates, drop nonfinite admissions, clip negative values to 0, sort by date. If empty, prediction=0. Let last_date/last_value; if target_end_date <= last_date, prediction=last_value. Else lag=(target_end_date-last_date).days and steps=max(1, int(round(lag/7))). If lag<=28, len(df)>=104, and steps<=13, fit statsmodels.tsa.holtwinters.ExponentialSmoothing on the weekly series with seasonal_periods=52, trend='add', damped_trend=True, seasonal='add', initialization_method='estimated', enforce_stationarity=False; prediction=max(0, forecast(steps)[-1]). If the fit or forecast is nonfinite, use the damped ratio fallback: A_t nearest target_end_date-364d within 7d; A_l nearest last_date-364d within 7d; if A_t>0 and A_l>0, prediction=A_t*(1+0.5*(min(2,max(0.5,last_value/A_l))-1)); else prediction=A_t if A_t>0 else last_value. If lag>28, use A_t nearest target_end_date-364d within 7d, else nearest target_end_date-365d within 28d; if valid use A_t else last_value. Write finite nonnegative JSON.", "rationale": "Parent short branch uses A_t=701 at 2023-11-25, last=347 at 2024-11-09, and A_l=462 at 2023-11-11, discarding earlier recent weeks 2024-10-19=135, 2024-10-26=113, and 2024-11-02=101; the repeated_predictions diagnostic suggests a stateful seasonal estimate is preferable.", "title": "Short-lag weekly seasonal ETS", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-11", "2023-11-25", "2024-11-09"], "expected": "last row 2024-11-09=347, target 2024-11-23 is 14 days later, history_rows=111, so steps=2 and the seasonal ETS branch is taken, producing a finite nonnegative forecast instead of fallback."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 407.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Current-level scaled prior-year target for short-lag origins with prior-year anchor for long lags.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28 (short-lag regime):
  - Find A_t: admissions at history date closest to (target_end_date - 364 days), within 7 days
  - Find A_l: admissions at history date closest to (last_date - 364 days), within 7 days
  - If both A_t and A_l are finite and > 0:
    - ratio = last_value / A_l, clamped to [0.5, 2.0]
    - prediction = A_t * (1 + 0.5 * (ratio - 1))
  - If A_l is missing or zero: use A_t if valid, else last_value
  - If A_t is missing or zero: use last_value
- If lag_days > 28 (long-lag regime):
  - Find nearest history date to (target_end_date - 365 days), within 28 days
  - If found: use that admissions value
  - Otherwise: prediction = last_value

Applicability: At 14-day lead times, the prior-year target week gives the seasonal level
while the current last observation gives the current season level. Scaling the prior-year
target by a damped current/prior-year last-week ratio makes the forecast depend on both
the specific target week's seasonal level and the current season's relative intensity.

Deviation from parent: The parent used last_value as the base scaled by A_t/A_l ratio.
This implementation uses A_t (prior-year target week) as the base, scaled by last_value/A_l
ratio. This better captures the seasonal level of the target week while adjusting for
current-season intensity relative to the prior-year same period.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value at the history date closest to target_date,
    accepting only dates within max_days. Returns None if no suitable date found."""
    if df.empty:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        val = df["admissions"].iloc[closest_idx]
        if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
            return float(val)
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Sort by date and retain only finite nonnegative admissions
        df = df.sort_values("date").reset_index(drop=True)
        df = df[
            df["admissions"].apply(
                lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            )
        ].reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # If target_end_date is not after last_date, just use last_value
            if target_end_date <= last_date:
                prediction = last_value
            else:
                lag_days = (target_end_date - last_date).days

                if lag_days <= 28:
                    # Short-lag regime: current-level scaled prior-year target
                    target_prior = target_end_date - timedelta(days=364)
                    last_prior = last_date - timedelta(days=364)

                    A_t = find_nearest_value(df, target_prior, max_days=7)
                    A_l = find_nearest_value(df, last_prior, max_days=7)

                    if A_t is None or A_t <= 0:
                        # A_t missing or zero: use last_value
                        prediction = last_value
                    elif A_l is None or A_l <= 0:
                        # A_l missing or zero: use A_t if valid, else last_value
                        prediction = A_t
                    else:
                        # Both valid: compute ratio and scale
                        ratio = last_value / A_l
                        # Clamp ratio to [0.5, 2.0]
                        ratio = max(0.5, min(2.0, ratio))
                        prediction = A_t * (1.0 + 0.5 * (ratio - 1.0))
                else:
                    # Long-lag regime: prior-year anchor
                    target_prior = target_end_date - timedelta(days=365)
                    date_diffs = (df["date"] - target_prior).abs()
                    min_diff = date_diffs.min()

                    if min_diff <= timedelta(days=28):
                        closest_idx = date_diffs.idxmin()
                        val = df["admissions"].iloc[closest_idx]
                        if (
                            isinstance(val, (int, float))
                            and math.isfinite(val)
                            and val >= 0
                        ):
                            prediction = float(val)
                        else:
                            prediction = last_value
                    else:
                        prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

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
