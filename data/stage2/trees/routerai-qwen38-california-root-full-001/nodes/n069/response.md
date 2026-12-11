```python
"""
Hybrid persistence + clipped seasonal ratio for long lag.

Mechanism:
- For short lag (<= 28 days): prediction = last observed admissions (persistence).
- For long lag (> 28 days):
  1. Find the prior-year target value (nearest observation to target_end_date - 364d within 14 days).
  2. Compute a year-over-year intensity ratio: for each of the last 8 observations,
     find the nearest prior-year observation (date - 364d within 14 days).
     Collect (current, prior) pairs where prior > 0.
     ratio = median(current/prior) over valid pairs.
  3. If fewer than 3 valid pairs, or if any prior-year value found is 0, set ratio = 1.0.
  4. Clip ratio to [0.5, 2.0].
  5. prediction = prior_year_target_value * clipped_ratio.
- Fallback: median of all admissions if no prior-year target found or prior target <= 0.
- Final clip: max(0, prediction).

Applicability: Best when the current season is measurably stronger or weaker than
the prior year at comparable calendar positions. The clipping prevents extreme
extrapolation from end-of-season comparisons where the ratio would be unreliable.
The short-lag persistence branch avoids unnecessary ratio computation when the target
is close to the last observation.

Deviation from parent: The parent uses a LightGBM model with lag-calendar features.
This implementation follows the planner direction (n033-d001) directly, using a simpler
and more interpretable ratio-based approach that is expected to be more robust with
the limited training data available (83-138 rows). The ratio is clipped to [0.5, 2.0]
to prevent extreme extrapolation, and a zero-prior guard sets ratio to 1.0.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, max_days=14):
    """Find the observation in df closest to target_date within max_days.
    Returns the admissions value as float, or None if not found."""
    if df.empty:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = date_diffs.idxmin()
        return float(df.loc[idx, "admissions"])
    return None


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
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short lag: persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long lag: clipped seasonal ratio
            # (a) Find prior-year target value
            prior_target_date = target_end_date - pd.Timedelta(days=364)
            prior_year_target = find_nearest_value(df, prior_target_date, max_days=14)

            if prior_year_target is None or prior_year_target <= 0:
                # Fallback: median of all admissions
                prediction = float(df["admissions"].median())
            else:
                # (b) Compute ratio from last 8 rows
                last_8 = df.iloc[-8:] if n >= 8 else df
                valid_pairs = []
                any_prior_zero = False

                for _, row in last_8.iterrows():
                    row_date = row["date"]
                    row_admissions = float(row["admissions"])
                    prior_date = row_date - pd.Timedelta(days=364)
                    prior_val = find_nearest_value(df, prior_date, max_days=14)
                    if prior_val is not None:
                        if prior_val == 0:
                            any_prior_zero = True
                        elif prior_val > 0:
                            valid_pairs.append(row_admissions / prior_val)

                # (c) If fewer than 3 valid pairs or any prior value is 0, ratio = 1.0
                if len(valid_pairs) < 3 or any_prior_zero:
                    ratio = 1.0
                else:
                    ratio = float(np.median(valid_pairs))

                # (d) Clip ratio to [0.5, 2.0]
                ratio = max(0.5, min(2.0, ratio))

                # (e) prediction = prior_year_target_value * clipped_ratio
                prediction = prior_year_target * ratio

    # Final clip: ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```