

```python
"""
Lag-adaptive persistence/analogue switch for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute gap_days = (target_end_date - last_observation_date).days.
2. If gap_days <= 28 (short lag, last observation is within ~4 weeks of target):
   forecast = last observation's admissions (persistence).
3. If gap_days > 28 (long lag, significant gap between last obs and target):
   Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
   Search history for exact date match. If found, use that value.
   If not found, search ±14 days for nearest available date and use its value.
   If still not found, use median of all history admissions.
4. Clamp forecast to max(0, forecast).

Rationale: For 28 of 35 origins the gap is only 14 days, meaning the last
observation is just 1 week before the target. In that regime, the most recent
value is a far better predictor than the same-week-last-year value. For the
7 long-lag origins (up to 203 days gap), the annual analogue is the best
available signal since recent values are too stale.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap: days between last observation and target_end_date
    last_obs_date = df.iloc[-1]["date"]
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: use persistence (last observation)
        forecast = float(df.iloc[-1]["admissions"])
    else:
        # Long lag: use annual analogue
        lookup_date = target_end_date - pd.Timedelta(days=364)

        # Primary: exact date match
        exact_match = df[df["date"] == lookup_date]

        if len(exact_match) > 0:
            forecast = float(exact_match.iloc[0]["admissions"])
        else:
            # Fallback 1: search ±14 days for nearest available date
            lower = lookup_date - pd.Timedelta(days=14)
            upper = lookup_date + pd.Timedelta(days=14)
            mask = (df["date"] >= lower) & (df["date"] <= upper)
            candidates = df[mask].copy()

            if len(candidates) > 0:
                candidates["distance"] = (candidates["date"] - lookup_date).abs()
                candidates = candidates.sort_values("distance")
                forecast = float(candidates.iloc[0]["admissions"])
            else:
                # Fallback 2: median of all history values
                forecast = float(df["admissions"].median())

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```