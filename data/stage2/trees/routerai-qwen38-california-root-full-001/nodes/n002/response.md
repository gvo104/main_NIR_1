```python
"""
Latest observation persistence for weekly CA influenza hospital admissions.

Mechanism:
- If the gap between the last observed date and target_end_date is <= 28 days,
  output the last observed admissions value (persistence).
- If no observations exist, output 0.
- If the gap > 28 days, fall back to the nearest prior-year same-week observation
  (target_end_date - 364 days) within 7 days; if none found, use overall median.

Applicability: Best when recent data is available (short lag). For long lags,
uses seasonal prior-year evidence.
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

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = df["admissions"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            prediction = float(last_value)
        else:
            # Fallback: nearest prior-year same-week within 7 days
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```