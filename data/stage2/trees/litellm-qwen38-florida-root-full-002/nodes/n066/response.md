

```python
#!/usr/bin/env python3
"""
Lag-gated additive seasonal blend for weekly Florida influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: prediction = last_value (pure persistence)
- If lag_days > 28: prediction = 0.5 * last_value + 0.5 * v_prior_target
  where v_prior_target is the admissions value at the history date closest to
  (target_end_date - 365 days), ties broken by earlier date.

Rationale: For long-lag origins (lag > 28 days), the last observation is from a
different season than the target. A 50/50 additive blend of the last value and
the prior-year target-week value captures the seasonal shift without the extreme
amplification risk of a multiplicative ratio. For short-lag origins, pure
persistence is optimal since the last observation is already close to the target.

Fallback: If the prior-year reference is not found in history, prediction = last_value.

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def find_nearest_value(df, candidate_date):
    """Find the admissions value from the row with date closest to candidate_date.
    Ties broken by earlier date. Returns None if df is empty."""
    if df.empty:
        return None
    distances = (df["date"] - candidate_date).abs()
    min_dist = distances.min()
    candidates = df[distances == min_dist]
    best_row = candidates.sort_values("date").iloc[0]
    return float(best_row["admissions"])


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop non-finite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Get last observation
            last_row = df.iloc[-1]
            last_date = last_row["date"]
            last_value = float(last_row["admissions"])

            # Compute lag
            lag_days = (target_end_date - last_date).days

            if lag_days <= 28:
                # Short-lag: pure persistence
                prediction = last_value
            else:
                # Long-lag: additive blend with prior-year target-week value
                candidate_date = target_end_date - pd.Timedelta(days=365)
                v_prior_target = find_nearest_value(df, candidate_date)

                if v_prior_target is not None and math.isfinite(v_prior_target):
                    prediction = 0.5 * last_value + 0.5 * v_prior_target
                else:
                    # Fallback: persistence
                    prediction = last_value

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```