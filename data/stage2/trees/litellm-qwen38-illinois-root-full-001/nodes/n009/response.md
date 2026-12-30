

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