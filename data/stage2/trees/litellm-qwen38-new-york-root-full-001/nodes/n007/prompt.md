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

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "Influenza seasons share similar weekly shapes but differ in peak intensity. The ratio of the current season's level to last year's level at the same calendar point captures the inter-year intensity shift. Multiplying the prior-year target-week value by this ratio yields a forecast that adapts to the current season's strength, outperforming both pure persistence (ignores seasonality) and pure seasonal naive (ignores intensity shift).", "implementation_instructions": "1. Read history.csv and task.json. Compute target_end_date. 2. Find last_obs_date = max(history.date). 3. Compute prior_year_last_obs = last_obs_date - 364 days. Find history row closest to prior_year_last_obs within 7 days; call its value base_prior. 4. If base_prior is not found or base_prior == 0: fall back to persistence (last observed value). 5. Compute ratio = last_observed_value / base_prior. 6. Compute analogue_date = target_end_date - 364 days. Find history row closest to analogue_date within 7 days; call its value target_prior. 7. If target_prior not found: fall back to persistence. 8. prediction = ratio * target_prior. 9. Clamp ratio to [0.1, 10] to avoid extreme values. 10. Clamp prediction to max(0, prediction), ensure finite. Required inputs: history.csv, task.json. No additional packages.", "rationale": "The seasonal naive parent (MAE=532.71) assumes the current season exactly replicates last year's level, which fails when the current season runs stronger or weaker. The recent value (55 at 2024-11-09) versus the prior-year same week (88 at 2023-11-11) shows a ratio of 0.625, indicating this season is running ~38% below last year at this point.", "title": "Ratio-adjusted seasonal forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "prediction = (55/88)*178 = 111.25 (ratio of last obs 55 to its prior-year value 88 at 2023-11-11, applied to target prior-year value 178 at 2023-11-25)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 532.7142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal naive forecast: annual analogue at same calendar week.

Mechanism: The value from the same calendar period in the prior year
(target_end_date - 364 days, i.e., exactly 52 weeks) is used as the
point forecast. This leverages the strong ~52-week seasonality in
influenza hospital admissions.

Applicability: Works regardless of observation lag because prior-year
data is always present in the history (history spans at least 2 full
flu seasons).

Fallback: If no observation is within 7 days of the analogue date,
use the median of all available observations.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Compute analogue date (exactly 52 weeks prior)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Find the row closest to analogue_date within 7 days
    history["diff"] = (history["date"] - analogue_date).abs()
    mask = history["diff"] <= pd.Timedelta(days=7)

    if mask.any():
        closest_idx = history["diff"][mask].idxmin()
        prediction = history.loc[closest_idx, "admissions"]
    else:
        # Fallback: median of all observations
        prediction = history["admissions"].median()

    # Clamp to nonnegative and ensure finite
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
