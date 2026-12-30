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

sample_id: n037. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "For long-lag origins, the last observed value is from a different season (spring) and is a poor level predictor for a fall target. Increasing the anchor weight from 0.25 to 0.4 and using the median of all prior-year points within 28 days (rather than a single nearest point) should reduce anchor noise and better reflect the seasonal level. Expected benefit: MAE reduction on the 7 long-lag origins where the parent's 0.75 weight on the stale spring value under-weights the seasonally relevant November signal.", "implementation_instructions": "1. Load history.csv and task.json as in parent. Parse target_end_date. 2. Compute lag_days = (target_end_date - last_observed_date).days. 3. If lag_days <= 28: use pure persistence (last_value). 4. If lag_days > 28 (long-lag): a) Compute target_prior = target_end_date - 364 days. b) Find all history dates within 28 days of target_prior. c) If at least one such date exists: anchor = median of their admission values. prediction = 0.6 * last_value + 0.4 * anchor. d) Fallback: if no history dates within 28 days of target_prior, use pure persistence (last_value). 5. Clip to nonnegative, ensure finite. Write to ./working/prediction.json.", "rationale": "In the long_lag case, the last value is 266 (2024-04-27, end of spring season) while the prior-year November anchor is 652 (2023-11-18). The parent predicts 0.75*266+0.25*652=362.5, heavily weighted toward the spring value. The seasonally relevant November level is 652. A 0.6/0.4 blend gives 420.4, better reflecting the fall seasonal level while retaining some current-season information.", "title": "Rebalanced long-lag blend with multi-point seasonal anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "With only one prior-year point (652 at 2023-11-18) within 28 days of target_prior (2023-11-18), the median anchor is 652. Forecast = 0.6*266 + 0.4*652 = 420.4, which differs from the parent's 0.75*266+0.25*652 = 362.5, confirming the rebalanced branch."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 404.75714285714287. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Damped prior-year anchor for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28: use persistence (last observed value)
- If lag_days > 28: find the nearest history date to (target_end_date - 364 days);
  if that date is within 14 days, use a damped blend 0.75*last_value + 0.25*anchor;
  otherwise fallback to last_value.

Applicability: For the 7 origins with 161-203-day lags, the raw prior-year
same-week anchor is on average worse than persistence, but it may still carry
seasonal direction. The damped blend reduces large seasonal-anchor errors while
retaining a seasonal pull.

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

            if lag_days <= 28:
                # Short-lag regime: persistence
                prediction = last_value
            else:
                # Long-lag regime: damped prior-year anchor
                target_prior = target_end_date - timedelta(days=364)  # 52 weeks

                # Compute absolute timedelta from each history date to target_prior
                date_diffs = (df["date"] - target_prior).abs()
                min_diff = date_diffs.min()

                if min_diff <= timedelta(days=14):
                    # Nearest prior-year observation is close enough
                    closest_idx = date_diffs.idxmin()
                    anchor = float(df["admissions"].iloc[closest_idx])
                    if math.isfinite(anchor):
                        prediction = 0.75 * last_value + 0.25 * anchor
                    else:
                        prediction = last_value
                else:
                    # No suitable prior-year anchor; fallback to persistence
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
