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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "The parent's pooled Ridge combines all 14-day and 161-203-day origins in one raw linear model, which is consistent with its worse aggregate MAE (466 vs 275). Stratifying by lag, standardising, modelling log1p counts, and requiring enough same-gap examples should make rare long-gap origins use the previous-year target instead of contaminated short-lag coefficients, reducing overall MAE.", "implementation_instructions": "Preserve the parent's single-output gap-aware seasonal method. Parse task.json and history.csv; keep rows date <= issue_date and sort. If empty write 0. Let last_date be the last retained date and gap=(target_end_date-last_date).days. Use the released lag set [14,161,168,175,182,189,196,203]; choose current L as gap if present, else the nearest lag within 3 days, else fallback. For each historical target d and each known L, create a training row only if d-L and d-364 are present (nearest within 3 days is acceptable for weekly Saturdays). Set y=log1p(value(d)); features are value(d-L), value(d-364), and value(d-L-364) with missing previous-year last value set to 0. All feature dates are <= d-L, matching information available at simulated origin d with lag L. Group rows by L. At test, compute x_last=value(last_date), x_t364=value(target_end_date-364), x_last364=value(last_date-364 or 0). If current L group has at least 50 rows and x_t364 is available, standardise each feature using training mean/std (std=0 -> scale 0), fit sklearn Ridge alpha=1.0 on log1p targets, predict, take expm1, and clamp to >=0. Otherwise fallback to x_t364 if finite and >=0, else x_last if finite and >=0, else 0. Ensure output finite nonnegative.", "rationale": "In the supplied long_lag case, history_rows=83, target_lag_days=203, x_last=86 on 2024-04-27, x_t364=72 on 2023-11-18, and x_last364=19 on 2023-04-29; the parent code fits all L_values together whenever total examples reach 20.", "title": "Lag-stratified log1p seasonal Ridge with long-gap prior fallback", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29", "2024-04-27"], "expected": "gap=203 selects L=203; with 83 rows the same-gap training count is below 50, so the program takes the seasonal fallback and writes 72 from 2023-11-18."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 466.03619077672414. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Gap-aware seasonal Ridge model for weekly Illinois influenza hospital admissions.

Mechanism: A Ridge regression model is trained on simulated forecast origins across
the history. For each potential target date d and lag L in {14,161,168,175,182,189,
196,203}, a training example is created with features [value(d-L), value(d-364),
value(d-L-364) or 0, L/7] and target value(d). Only observations <= d-L are used,
matching the information available at the simulated origin. At prediction time, the
same feature structure is applied using the actual last observation date, the
previous-year target date, the previous-year last-observation date, and the gap.

Applicability: Most beneficial when the last observation is far from the target
(large seasonal gap of 161-203 days), where the naive last-observation baseline
captures the wrong season. For short gaps (14 days), the model still leverages
seasonal information. Falls back to the previous-year same-date value when the
model cannot be trained (fewer than 20 examples) or when the previous-year target
value is unavailable.

Deviation: None from the planner direction. The 'nearest within 3 days' tolerance
is implemented but rarely triggered since all L values are multiples of 7 and
dates are weekly Saturdays.
"""

import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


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

    # Compute gap
    gap = (target_end_date - last_date).days

    # Test features
    x_last = date_to_val[last_date]

    # x_t364: value at target_end_date - 364
    t364_date = target_end_date - pd.Timedelta(days=364)
    x_t364 = get_value(t364_date)

    # x_last364: value at last_date - 364
    last364_date = last_date - pd.Timedelta(days=364)
    x_last364 = get_value(last364_date)
    if x_last364 is None:
        x_last364 = 0.0

    x_gap = gap / 7.0

    # Fallback function
    def fallback():
        if x_t364 is not None:
            return max(0.0, x_t364)
        elif x_last is not None:
            return max(0.0, x_last)
        else:
            return 0.0

    # If x_t364 is missing, use fallback immediately
    if x_t364 is None:
        prediction = fallback()
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Training: simulate forecast origins
    L_values = [14, 161, 168, 175, 182, 189, 196, 203]
    X_train = []
    y_train = []

    for d in all_dates:
        for L in L_values:
            d_L = d - pd.Timedelta(days=L)
            d_364 = d - pd.Timedelta(days=364)

            # d-L must be within the available history range
            if d_L < first_date:
                continue

            # Check if d-L exists (exact or nearest within 3 days)
            val_d_L = get_value(d_L)
            if val_d_L is None:
                continue

            # Check if d-364 exists (exact or nearest within 3 days)
            val_d_364 = get_value(d_364)
            if val_d_364 is None:
                continue

            # d-L-364: previous year of the last available date
            d_L_364 = d_L - pd.Timedelta(days=364)
            val_d_L_364 = get_value(d_L_364)
            if val_d_L_364 is None:
                val_d_L_364 = 0.0

            # All feature dates are <= d_L, so the "only rows <= d-L" constraint
            # is naturally satisfied.
            y = date_to_val[d]
            features = [val_d_L, val_d_364, val_d_L_364, L / 7.0]
            X_train.append(features)
            y_train.append(y)

    # Fit Ridge if at least 20 examples; otherwise fallback
    if len(X_train) >= 20:
        X_train_arr = np.array(X_train, dtype=np.float64)
        y_train_arr = np.array(y_train, dtype=np.float64)

        model = Ridge(alpha=1.0)
        model.fit(X_train_arr, y_train_arr)

        # Predict on test features
        X_test = np.array([[x_last, x_t364, x_last364, x_gap]], dtype=np.float64)
        prediction = float(model.predict(X_test)[0])

        # Replace nonfinite with fallback
        if not np.isfinite(prediction):
            prediction = fallback()

        # Clip to nonnegative
        prediction = max(0.0, prediction)
    else:
        prediction = fallback()

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    if prediction < 0.0:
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
