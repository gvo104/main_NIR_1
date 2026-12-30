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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "For lags exceeding 150 days the last observation is from a different influenza season (e.g., spring tail vs. winter peak) and has very limited predictive value for the target period. Increasing the prior-year anchor weight from 0.25 to 0.60 (and reducing the stale value weight from 0.75 to 0.40) should reduce MAE on the 7 long-lag origins by anchoring the forecast more firmly to the seasonally-relevant prior-year level.", "implementation_instructions": "Read history.csv and task.json. Compute lag_days = (target_end_date - last_date).days. If lag_days > 150: find nearest history date to (target_end_date - 364d); if within 14 days, prediction = 0.4 * last_value + 0.6 * anchor. If anchor not available within 14 days, fall back to persistence (last_value). If 28 < lag_days <= 150: keep the parent's 0.75*last + 0.25*anchor logic. If lag_days <= 28: keep the parent's seasonal ratio logic unchanged. Clip to nonnegative. Ensure finite. Fallback for missing anchor: persistence.", "rationale": "In the long_lag case, the last observation (266 on 2024-04-27) is from the tail of the spring season, 203 days before the November target. The prior-year anchor (652 on 2023-11-18) is the only seasonally-matched reference. The parent's 0.75 weight on the stale April value produces 362.5, which is 44% below the prior-year level. Given that influenza winter peaks are driven by the winter season dynamics (not the prior spring tail), the anchor should dominate more heavily.", "title": "Stronger prior-year anchor for very long lags", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "prediction = 0.4*266 + 0.6*652 = 497.6, which is substantially closer to the prior-year anchor (652) than the parent's 362.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
