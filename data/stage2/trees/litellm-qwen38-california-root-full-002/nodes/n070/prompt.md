# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n070. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d000", "hypothesis": "At 14-day gaps the parent's last observation captures the current level but discards within-season progression. The one-year-ago target/current admission ratio indicates whether the target week is historically higher or lower than the current week. A capped blend of the last week with this ratio should reduce MAE on short-lag origins during seasonal rise or decline, and it changes the repeated parent output when the ratio is not near 1.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date; coerce admissions to numeric; keep rows with date <= issue_date and finite admissions. If no rows, write 0. Let last_date and last_val be the final row and gap=(target_end_date-last_date).days. If gap <= 28: choose target_ref as the finite row closest to target_end_date-364 days within 21 days, and cur_ref closest to last_date-364 days within 21 days; ties choose the earlier date. If target_ref is missing or nonpositive, set forecast=last_val. If cur_ref is missing or <=0, set ratio=1. Otherwise ratio=clip(target_ref/cur_ref, 0.5, 2.5). Set seasonal=last_val*ratio if last_val>0 else (target_ref if target_ref is finite and positive else 0). forecast=0.75*last_val+0.25*seasonal. If gap > 28: use the parent long-lag rule, mean of rows within 14 days of target_end_date-364 days; if none, median of last 4 rows; if none, last_val. Clip forecast to >=0, ensure finite, and write it.", "rationale": "The short_lag case shows last week 2024-11-09=142, one-year-ago target 2023-11-25=459, and one-year-ago current 2023-11-11=231, so the historical target/current ratio is about 1.99 while the parent predicts only 142.", "title": "Short-lag last-week forecast adjusted by one-year-ago target/current ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "short_lag enters gap<=28; using supplied exact refs 2023-11-25=459 and 2023-11-11=231 with last=142, ratio=459/231 is inside the cap; prediction=142*(0.75+0.25*459/231) ~= 177.04, finite and >142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0457142857142. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Last-observation short-lag forecast for weekly California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): use the single last observation (last_admissions).
  This captures the current admissions level directly, which is especially
  effective during rapid seasonal rises where the most recent week best
  represents the current state.
- Long-lag (gap > 28 days): compute analogue_date = target_end_date - 364 days.
  Select all history rows where abs(date - analogue_date) <= 14 days.
  If at least one such row exists, forecast = mean of their admissions.
  If no rows within ±14 days, fall back to median of last 4 observations,
  then single last observation.
- Clip to max(0, forecast). Ensure finite.

Applicability: Works across all 35 rolling origins. The short-lag origins
(~28 of them with 14-day gap) benefit from the last observation which
avoids the regression-to-mean introduced by averaging with a potentially
stale prior week. The 7 long-lag origins use the same multi-week seasonal
analogue as the parent.

Deviation from parent: The parent used the mean of the last two observations
for short-lag forecasts, which introduced a 2-week-mean regression that
hurt MAE (604.274 vs ancestor ~516). This version reverts to the single
last observation for short-lag, matching the ancestor approach.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Coerce admissions to float, drop nonfinite
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

    # Filter: keep rows with date <= issue_date when issue_date is present
    if "issue_date" in task:
        issue_date = pd.Timestamp(task["issue_date"])
        df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no valid rows remain, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df["date"].iloc[-1]
    last_admissions = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: use the last observation directly
        forecast = last_admissions
    else:
        # Long-lag: annual analogue with multi-week average
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±14 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.mean())
        else:
            # Fallback: median of last 4 observations
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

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
