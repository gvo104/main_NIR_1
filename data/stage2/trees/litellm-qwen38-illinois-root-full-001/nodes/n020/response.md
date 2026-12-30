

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