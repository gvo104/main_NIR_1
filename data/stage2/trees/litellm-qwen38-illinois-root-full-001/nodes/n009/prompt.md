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

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "A learned gap-aware linear model can combine previous-year target, last available value, last previous-year value, and availability gap. It should lower MAE by using multi-year seasonal lag relationships, especially for the seven 161-203-day origins, while a fallback preserves the parent's success if training is insufficient.", "implementation_instructions": "Read inputs; parse dates, sort, keep <= issue_date; map date->value. Last_date=max date; gap=(target_end-last_date).days. Test features: x_last=value[last_date] or 0; x_t364=value[target_end-364] or 0; x_last364=value[last_date-364] or 0; x_gap=gap/7. If x_t364 is missing, use fallback. Training: for each historical target date d and each L in {14,161,168,175,182,189,196,203}, if d-L and d-364 exist (exact or nearest within 3 days), use y=value[d] and features value[d-L], value[d-364], value[d-L-364] or 0, L/7. Use only rows <= d-L, matching the simulated horizon. Fit sklearn.linear_model.Ridge(alpha=1.0) if at least 20 examples; otherwise fallback. Predict, replace nonfinite with fallback, clip to 0. Fallback: if x_t364 exists use it; elif x_last exists use x_last; else 0. If a ratio fallback is used and last364=0, do not divide and use x_t364 or x_last. Ridge is deterministic; runtime is small.", "rationale": "Long_lag has 83 rows spanning two seasons and shows 2024-04-27=86, 2023-11-18=72, and 2023-04-29=19. The parent would repeat 86 and discard the prior-year target and last-year spring value. The released validation lags (14 and 161-203 days) support gap-aware training.", "title": "Gap-aware seasonal Ridge model", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Enters Ridge branch (training count >=20) and uses test features target_prev 2023-11-18=72, last 2024-04-27=86, gap 203, last_prev 2023-04-29=19; writes finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 275.22857142857146. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Naive Last Observation forecast for weekly Illinois influenza hospital admissions.

Mechanism: The forecast is the admissions value of the last row in history.csv,
clamped to be nonnegative. This serves as a simple baseline that captures the
current level when the last observation is recent (short-lag regime). In the
long-lag regime (last observation > 60 days before target), this provides an
unreliable estimate from the wrong season.

Applicability: Most reliable when the last observation is 1-2 weeks old and
in-season. Unreliable when there is a large seasonal gap between the last
observation and the target date.

No fitting or calendar computation needed.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Get the last row's admissions value
        last_value = df.iloc[-1]["admissions"]
        prediction = max(0, float(last_value))

    # Ensure prediction is finite and nonnegative
    if not (prediction == prediction):  # NaN check
        prediction = 0.0
    if prediction < 0:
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
