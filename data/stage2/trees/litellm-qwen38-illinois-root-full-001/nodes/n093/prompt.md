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

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "For the 7 origins with 161-203 day gaps, the most recent available prior-year value at the target week is a cleaner seasonal baseline than an unweighted average of up to three prior years. Using k=1 when available, with k=2 or k=3 only as fallbacks, should reduce large-gap MAE by avoiding older atypical seasons and should match the direct seasonal anchor in the fixed long_lag case.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep rows with date <= issue_date and sort; if empty write 0.0. Compute last_date, last_val, and gap=(target_end_date-last_date).days. Reuse the parent get_value helper with 3-day tolerance. If gap <=21, use the parent short-lag branch unchanged. If gap >21, scan k=1,2,3; date_k=target_end_date-364*k days; val_k=get_value(date_k); the first finite val_k is prediction. If no val_k is found, prediction=last_val. If last_val is nonfinite, prediction=0.0. Clamp to max(0.0, float(prediction)). No division is used, so there is no zero-denominator case; a found zero admissions value is a valid forecast. This changes only the large-gap aggregation from an unweighted mean to the most recent available target-prior observation.", "rationale": "Parent n045 has MAE 279.150, worse than ancestor n021 268.193, while its short-lag code is the same seasonal ratio; this makes the changed large-gap aggregation a plausible target for improvement. The fixed long_lag case supplies a direct target-prior observation 2023-11-18=72.", "title": "Long-gap most-recent seasonal baseline", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "gap is 203 days, so it takes the large-gap branch; because target_end_date-364 days resolves to 2023-11-18=72, the first found target-prior value is 72 and the program writes exactly 72, not the last spring value 86 from 2024-04-27."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 279.1504022500888. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal baseline forecaster for weekly Illinois influenza hospital admissions.

Mechanism: For short gaps (<=21 days between last observation and target end date),
uses the parent's single-ratio seasonal logic: ratio = last_val / last_prior clipped
to [0.25, 4], prediction = target_prior * ratio.

For large gaps (>21 days), instead of using only the most recent prior year's value
at the target week, this collects values at target_end_date - 364*k days for k in
[1, 2, 3] and averages all available values. This provides a more robust seasonal
baseline by reducing sensitivity to an atypically high or low single year.

Applicability: Most effective for the 7 large-gap origins (161-203 days) where the
last observation is far from the target. With 83+ rows of history spanning ~2 years,
a second prior-year observation at the same calendar week is typically available,
and averaging 2-3 years' values reduces variance of the seasonal estimate.

Deviation: None from the planner direction. The implementation follows the specified
formula exactly: for large gaps, collect values at target_end_date - 364*k for
k in [1, 2, 3] with 3-day tolerance, average all non-None values, fall back to
last_val if none exist.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    first_date = all_dates[0]
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        if target_date in date_to_val:
            return date_to_val[target_date]
        best_val = None
        best_dist = 4  # must be <= 3
        for d in all_dates:
            dist = abs((d - target_date).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = date_to_val[d]
        return best_val

    # Compute gap in days
    gap = (target_end_date - last_date).days

    # Fallback function
    def fallback():
        if last_val is not None and np.isfinite(last_val):
            return max(0.0, float(last_val))
        return 0.0

    if gap <= 21:
        # Short-lag branch: seasonal ratio (unchanged from parent)
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = get_value(target_prior_date)

        last_prior_date = last_date - pd.Timedelta(days=364)
        last_prior = get_value(last_prior_date)

        if (
            last_prior is not None
            and last_prior > 0
            and target_prior is not None
            and target_prior > 0
        ):
            ratio = last_val / last_prior
            ratio = float(np.clip(ratio, 0.25, 4.0))
            prediction = target_prior * ratio
        else:
            prediction = last_val
    else:
        # Large gap branch: multi-year seasonal baseline
        collected_values = []
        for k in [1, 2, 3]:
            date_k = target_end_date - pd.Timedelta(days=364 * k)
            val_k = get_value(date_k)
            if val_k is not None:
                collected_values.append(val_k)

        if len(collected_values) >= 1:
            prediction = float(np.mean(collected_values))
        else:
            prediction = last_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = fallback()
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
