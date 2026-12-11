```python
"""
Two-week average for short-lag persistence, with multi-year seasonal median for long-lag.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  Use the mean of the last two observed admissions values. This reduces the
  variance of the forecast estimator compared to pure persistence, since a
  single week may represent an upward or downward spike relative to the
  underlying level. Fallback: if only 1 row exists, use that single value
  (reduces to persistence). If 0 rows, prediction = 0.
- For long-lag origins (>28 days): build a candidate set by iterating k=1,2,...
  computing candidate_date = target_end_date - 364*k, and for each candidate date
  finding the nearest history row within 7 days (earlier date wins ties). Include
  the admissions value if found. Stop when candidate_date is earlier than the
  first history date. Prediction = median of all candidate admissions (average of
  two middle values for even count).
  If candidate set is empty, fall back to nearest prior-year target within 7 days;
  if that is missing, use median of all admissions; if history is empty, 0.
- Clip to finite nonnegative.

Applicability: Best when the last observation is close to the target date
(2-week average captures recent level while smoothing single-week noise) or when
multiple prior-year same-week observations are available (median provides a more
stable seasonal level than a single year's value, reducing sensitivity to
atypical peaks).

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple. Uses earlier date for ties (df is sorted ascending).
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[min_diff_pos]), True
    return None, False


def main():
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
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: mean of last two observations
            if n >= 2:
                second_last_value = float(df["admissions"].iloc[-2])
                prediction = (last_value + second_last_value) / 2.0
            else:
                # Fallback: only 1 row, reduce to persistence
                prediction = last_value
        else:
            # Long-lag: multi-year same-week seasonal median
            first_date = df["date"].iloc[0]
            candidates = []
            k = 1
            while True:
                candidate_date = target_end_date - pd.Timedelta(days=364 * k)
                if candidate_date < first_date:
                    break
                val, found = find_nearest_obs(df, candidate_date, max_days=7)
                if found and val is not None:
                    candidates.append(val)
                k += 1

            if candidates:
                prediction = float(np.median(candidates))
            else:
                # Fallback: nearest prior-year target within 7 days
                prior_year_target = target_end_date - pd.Timedelta(days=364)
                prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)
                if found and prior_val is not None:
                    prediction = prior_val
                else:
                    prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```