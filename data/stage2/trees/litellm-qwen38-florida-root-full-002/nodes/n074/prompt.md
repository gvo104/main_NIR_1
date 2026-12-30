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

sample_id: n074. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d000", "hypothesis": "During peak flu season the year-over-year week-over-week change is better captured by an additive difference than a multiplicative ratio. When the prior-year target week is substantially higher than the prior-year same-week-as-last-obs, the additive adjustment adds that absolute seasonal acceleration to the current level, producing a higher forecast that better reflects the steepening curve. Expected to reduce MAE on the 28 short-lag origins where the series is in an upward seasonal trajectory.", "implementation_instructions": "Read history.csv and task.json as in the parent. Compute lag_days. If lag_days <= 28 (short-lag): (a) find nearest history date to (last_date - 364d) -> prior_last_val; (b) find nearest history date to (target_end_date - 364d) -> prior_target_val. If both within 14 days: seasonal_forecast = last_value + (prior_target_val - prior_last_val). prediction = 0.8 * last_value + 0.2 * seasonal_forecast. If prior_target_val - prior_last_val is negative (prior year was declining), still apply the additive adjustment (it will reduce the forecast below persistence). Fallback: if either prior-year date is not within 14 days, use persistence (last_value). If lag_days > 28, keep the parent's long-lag logic unchanged (0.75*last + 0.25*anchor). Clip to nonnegative. Ensure finite output.", "rationale": "In the short_lag case, the prior-year went from 462 (2023-11-11) to 701 (2023-11-25), an absolute increase of 239. The parent's multiplicative ratio (347/462=0.751) scales the target to 526, yielding a blended forecast of ~383. The additive approach gives 347+239=586, blended to ~395, which better reflects the absolute seasonal acceleration observed in the prior year's peak trajectory.", "title": "Additive seasonal adjustment for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "prediction = 0.8*347 + 0.2*(347 + (701-462)) = 0.8*347 + 0.2*586 = 394.8, which is greater than the parent's ~383 and greater than last_value 347"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 393.7497206899337. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal ratio adjustment for short-lag origins with damped prior-year anchor for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days > 28 (long-lag): find nearest history date to (target_end_date - 364 days);
  if within 14 days, use 0.75*last_value + 0.25*anchor; else persistence.
- If lag_days <= 28 (short-lag):
  a) Find nearest history date to (last_observed_date - 364 days) -> prior_last_val
  b) Find nearest history date to (target_end_date - 364 days) -> prior_target_val
  c) If both within 14 days and prior_last_val > 0:
     r = last_value / prior_last_val
     seasonal_forecast = r * prior_target_val
     prediction = 0.8 * last_value + 0.2 * seasonal_forecast
  d) Fallback to persistence (last_value) if conditions not met.

Applicability: For short-lag origins, the prior-year week-over-week trajectory
(rise or fall) provides directional signal. The ratio-scaled prior-year target
anticipates seasonal acceleration or deceleration that pure persistence misses.
For long-lag origins, the damped blend retains seasonal pull while limiting
anchor error.

Deviation: None from the selected direction.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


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

            lag_days = (target_end_date - last_date).days

            if lag_days > 28:
                # Long-lag regime: damped prior-year anchor
                target_prior = target_end_date - timedelta(days=364)

                date_diffs = (df["date"] - pd.Timestamp(target_prior)).abs()
                min_diff = date_diffs.min()

                if min_diff <= timedelta(days=14):
                    closest_idx = date_diffs.idxmin()
                    anchor = float(df["admissions"].iloc[closest_idx])
                    if math.isfinite(anchor):
                        prediction = 0.75 * last_value + 0.25 * anchor
                    else:
                        prediction = last_value
                else:
                    prediction = last_value
            else:
                # Short-lag regime: seasonal ratio adjustment
                # a) Find nearest history date to (last_observed_date - 364 days)
                prior_last_target = last_date - timedelta(days=364)
                prior_last_target_ts = pd.Timestamp(prior_last_target)
                date_diffs_last = (df["date"] - prior_last_target_ts).abs()
                min_diff_last = date_diffs_last.min()

                # b) Find nearest history date to (target_end_date - 364 days)
                prior_target_target = target_end_date - timedelta(days=364)
                prior_target_target_ts = pd.Timestamp(prior_target_target)
                date_diffs_target = (df["date"] - prior_target_target_ts).abs()
                min_diff_target = date_diffs_target.min()

                if min_diff_last <= timedelta(days=14) and min_diff_target <= timedelta(
                    days=14
                ):
                    closest_last_idx = date_diffs_last.idxmin()
                    prior_last_val = float(df["admissions"].iloc[closest_last_idx])

                    closest_target_idx = date_diffs_target.idxmin()
                    prior_target_val = float(df["admissions"].iloc[closest_target_idx])

                    if prior_last_val > 0:
                        r = last_value / prior_last_val
                        seasonal_forecast = r * prior_target_val
                        prediction = 0.8 * last_value + 0.2 * seasonal_forecast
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
