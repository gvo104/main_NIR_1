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

sample_id: n068. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d000", "hypothesis": "For the 28 short-lag origins (14-day gap), scaling the annual analogue by the ratio of the current last value to the same week last year captures both the current season's intensity and the seasonal shape, reducing MAE versus pure persistence which discards all seasonal context. Expected effect: moderate improvement on short-lag origins where the flu season is in progress and the seasonal shape is informative.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute gap = (target_end_date - last_date).days. If gap <= 60 (short-lag): (1) Compute last_year_last_target = last_date - 364 days. Find the row in df whose date is closest to last_year_last_target; if within 14 days, call its value ly_last, else fallback to pure persistence (prediction = last_value). (2) Compute last_year_target = target_end_date - 364 days. Find the row closest to last_year_target; if within 14 days, call its value ly_target, else fallback to pure persistence. (3) If ly_last > 0: ratio = last_value / ly_last; prediction = ly_target * ratio. If ly_last == 0: prediction = last_value (avoid division by zero). (4) Clamp prediction to >= 0. If gap > 60 (long-lag): keep the parent's logic unchanged (0.3*last + 0.7*analogue with 14-day tolerance, median fallback). Write prediction to ./working/prediction.json.", "rationale": "The parent uses pure persistence for short-lag, discarding the annual analogue which is available in history (e.g., 2023-11-25=701 for a November target). The ancestor path shows n006 (405.94) improved over n000 (407.74) by using the analogue for long-lag, confirming the analogue signal has value. The seasonal ratio method uses a different mechanism than blending: it preserves the shape of last year's season while scaling to the current level.", "title": "Seasonal ratio scaling for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Both analogue lookups succeed: 2023-11-11 (462) matches last_year_last_target exactly, 2023-11-25 (701) matches last_year_target exactly. Branch taken: ratio=347/462, prediction=701*(347/462)≈526.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 410.1485714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Analogue-dominant long-lag blend (30/70) for weekly Florida influenza hospital admissions.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 60 (short lag): prediction = last_value (pure persistence)
- If gap > 60 (long lag):
  - Find annual analogue: the observation whose date is closest to (target_end_date - 364 days)
  - If no observation within 14 days of the analogue date, use median of all admissions
  - prediction = 0.3 * last_value + 0.7 * analogue_value
- Clamp to >= 0.

Rationale: For long-lag origins (gap > 60 days), the last observation is from a
different flu season (e.g., spring) while the target is in fall. The annual analogue
(same week last year) is more relevant than the current spring level. Weighting the
analogue at 70% and the last value at 30% reduces contamination from the irrelevant
spring level while retaining some information from the current year's observed magnitude.

Deviation from parent: The parent used two-week smoothed persistence for short-lag
and a 50/50 blend for long-lag. This direction uses pure persistence for short-lag
and a 30/70 blend (favouring the analogue) for long-lag.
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

    # Fallback: if no history rows, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: pure persistence
        prediction = last_value
    else:
        # Long lag: blend last value with annual analogue (30/70)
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

        prediction = 0.3 * last_value + 0.7 * analogue_value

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
