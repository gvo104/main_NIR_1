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

sample_id: n042. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d000", "hypothesis": "The parent's huge MAE can be reduced by keeping its lag-stratified seasonal features but preventing unbounded expm1 extrapolation and gating the learned output with a recent same-lag backtest. When the seasonal anchor is present, the bounded forecast should stay near previous-year and last-observation estimates; when not, it reverts to those simple signals.", "implementation_instructions": "1) Read ./input/task.json and ./input/history.csv, sort by date, keep date <= issue_date; if empty write 0. 2) gap = (target_end_date - last_date).days; choose current_L from [14,161,168,175,182,189,196,203] exactly or nearest within 3 days; if none, use previous-year target if available else last else 0. 3) Build current-L training rows for historical target dates d where d-L and d-364 are available: features [value(d-L), value(d-364), value(d-L-364 or 0)], y=log1p(value(d)). All features are before d, matching horizon L; live features use last_date as approximately d-L and target_end_date-364 as d-364. 4) For any target d, let last_for_d be latest obs <= d-L (live: last_date). Compute ratio(d) from up to 3 latest dates <= last_for_d that have paired values 364 days earlier (nearest within 3 days): ratio=mean(current)/mean(paired previous year); if no pairs or denominator 0 then 1, clipped [0.25,4]. Candidates: last_for_d; prev=value(d-364); prev*ratio(d); Ridge prediction. For Ridge, standardize features with std=0 -> 0, fit on current-L rows with target date < d for backtest or all current-L rows for live; predict log1p, expm1; omit Ridge if fewer than 10 rows. 5) Cap each candidate to [0, 4*max(1, last_for_d, prev if finite else 0)] and replace nonfinite by last_for_d then 0. 6) Backtest on the 12 most recent current-L targets with at least 5 training rows before them; select candidate with lowest MAE, with ties choosing the earlier candidate. If no valid backtest, choose prev if available else last. Write selected finite nonnegative forecast.", "rationale": "n020 has MAE 1187735 versus n003 275 and n009 466, while its source fits Ridge on log1p features, applies expm1, and only falls back when the current lag group has fewer than 50 rows or x_t364 is missing, leaving an unbounded finite extreme path.", "title": "Bounded backtested lag-stratified seasonal Ridge", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "gap=14, so current_L=14; with 2024-11-09=34 and 2023-11-25=102, the selected capped candidate is finite, nonnegative, and <=4*max(34,102)=408."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 1187735.326969138. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-stratified log1p seasonal Ridge with long-gap prior fallback.

Mechanism: Instead of pooling all lag values in one model (as the parent does),
this implementation stratifies training examples by lag L. For each lag in the
released set [14, 161, 168, 175, 182, 189, 196, 203], training rows are created
only when both d-L and d-364 are available (nearest within 3 days tolerance).
The target is log1p(value(d)) and features are [value(d-L), value(d-364),
value(d-L-364 or 0)]. At test time, the current gap determines which L group
to use. If that group has at least 50 rows and x_t364 is available, features
are standardised (std=0 -> standardized value 0) and Ridge (alpha=1.0) is fit
on log1p targets; the prediction is expm1'd and clamped to >= 0. Otherwise,
the fallback is x_t364 (previous-year same-date value), then x_last, then 0.

Applicability: Most beneficial for long-gap origins (161-203 days) where the
parent's pooled model is contaminated by short-lag coefficients. The stratified
approach ensures that rare long-gap origins use the seasonal prior (previous-year
target) rather than a model dominated by short-lag patterns.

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

    # Choose current L from the released lag set
    L_values = [14, 161, 168, 175, 182, 189, 196, 203]
    if gap in L_values:
        current_L = gap
    else:
        # Nearest lag within 3 days
        best_L = None
        best_dist = 4
        for L in L_values:
            dist = abs(gap - L)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_L = L
        if best_L is not None:
            current_L = best_L
        else:
            # No matching lag: use fallback directly
            t364_date = target_end_date - pd.Timedelta(days=364)
            x_t364 = get_value(t364_date)
            x_last = date_to_val[last_date]
            if x_t364 is not None and np.isfinite(x_t364) and x_t364 >= 0:
                prediction = max(0.0, x_t364)
            elif x_last is not None and np.isfinite(x_last) and x_last >= 0:
                prediction = max(0.0, x_last)
            else:
                prediction = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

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

    # Fallback function
    def fallback():
        if x_t364 is not None and np.isfinite(x_t364) and x_t364 >= 0:
            return max(0.0, x_t364)
        elif x_last is not None and np.isfinite(x_last) and x_last >= 0:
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

    # Training: simulate forecast origins, grouped by L
    train_by_L = {L: [] for L in L_values}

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

            # d-L-364: previous year of the lagged date
            d_L_364 = d_L - pd.Timedelta(days=364)
            val_d_L_364 = get_value(d_L_364)
            if val_d_L_364 is None:
                val_d_L_364 = 0.0

            y = np.log1p(date_to_val[d])
            features = [val_d_L, val_d_364, val_d_L_364]
            train_by_L[L].append((features, y))

    # Check if current L group has at least 50 rows
    current_group = train_by_L.get(current_L, [])

    if len(current_group) >= 50:
        X_train = np.array([row[0] for row in current_group], dtype=np.float64)
        y_train = np.array([row[1] for row in current_group], dtype=np.float64)

        # Standardise features: std=0 -> standardized value 0
        means = X_train.mean(axis=0)
        stds = X_train.std(axis=0)

        def standardize(x):
            result = np.zeros_like(x, dtype=np.float64)
            for i in range(len(x)):
                if stds[i] > 0:
                    result[i] = (x[i] - means[i]) / stds[i]
            return result

        X_train_std = np.array([standardize(row) for row in X_train], dtype=np.float64)

        # Test features
        x_test_raw = np.array([x_last, x_t364, x_last364], dtype=np.float64)
        x_test_std = standardize(x_test_raw)

        model = Ridge(alpha=1.0)
        model.fit(X_train_std, y_train)
        pred_log = float(model.predict(x_test_std.reshape(1, -1))[0])
        prediction = float(np.expm1(pred_log))

        if not np.isfinite(prediction):
            prediction = fallback()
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
