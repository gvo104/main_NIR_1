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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d001", "hypothesis": "A single-point annual analogue is subject to week-to-week noise in flu admissions. Averaging all observations within a 12-week window centered on the analogue date captures the robust seasonal level while smoothing stochastic variation. Expected effect: reduced variance in the long-lag forecast, particularly beneficial when the single analogue point happens to be an outlier relative to the surrounding weeks.", "implementation_instructions": "For long-lag origins (gap>60): compute analogue_center = target_end_date - 364 days. Select all history rows with dates in [analogue_center - 42 days, analogue_center + 42 days]. If count >= 2, set analogue_value = mean of their admissions. If count < 2, fall back to the single closest observation to analogue_center (as in parent). If no observations at all within 14 days of analogue_center, use median of all history as ultimate fallback. Blend: prediction = 0.50 * last_value + 0.50 * analogue_value. For short-lag (gap<=60): prediction = last_value. Clamp to >= 0. Write to ./working/prediction.json. Fallback: if fewer than 2 history rows, use the single available value.", "rationale": "The parent uses one observation (closest to target-364d) as the entire seasonal signal for long-lag origins. For the long_lag case this is 2023-11-18=652. Flu admissions fluctuate substantially week-to-week within the peak season (e.g., short_lag calendar rows show 462 on 2023-11-11 and 701 on 2023-11-25), so a window average would provide a more stable seasonal estimate.", "title": "Peak-season window average analogue", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Long-lag branch taken (gap=203>60); window [2023-10-07, 2023-12-30] contains multiple observations including 2023-11-18=652; analogue = mean of all rows in that window; prediction = 0.5*266 + 0.5*analogue_mean, which differs from parent's 555.0"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 411.2142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual-analogue-dominant long-lag blend for weekly Florida influenza
hospital admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (persistence).
- If gap > 60 days, blend the last observed value with the annual analogue at
  25/75 weight (last/analogue): prediction = 0.25 * last_value + 0.75 * analogue_value.
  The annual analogue is the observation closest to (target_end_date - 364 days).
  If no observation is within 14 days of the analogue date, use the median of
  all observations as the analogue component.
- Clamp to >= 0.

Rationale: For long-lag origins where the last observation is from a different
seasonal phase (e.g., spring tail) than the target (e.g., winter peak), the last
value carries little signal about the target week. Shifting the blend weight from
50/50 to 25/75 anchors the forecast more heavily to the correct seasonal level
captured by the annual analogue, reducing MAE on the 7 long-lag origins.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history has fewer than 2 rows, use the single value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value
        prediction = last_value
    else:
        # Long lag: blend last value with annual analogue at 25/75
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to the analogue target
        date_diffs = (df["date"] - analogue_target).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days

        if min_diff_days <= 14:
            analogue_value = float(df.iloc[idx]["admissions"])
        else:
            # Fallback for analogue: median of all observations
            analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.25 * last_value + 0.75 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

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
