

```python
"""
Max(persistence, analogue) for long-lag origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28: forecast = last_obs (persistence, unchanged from parent).
5. If gap_days > 28:
   a) lookup_date = target_end_date - 364 days (preserves Saturday).
   b) Search history for exact date match on lookup_date.
   c) If not found, search within +/-14 days for nearest date.
   d) If found: forecast = max(last_obs, found_admissions).
   e) If not found: forecast = last_obs (persistence fallback).
6. Clamp forecast to max(0.0, forecast).
7. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
The parent's pure-analogue strategy for long-lag origins makes overall MAE worse
than baseline (416.54 vs 407.74), meaning the analogue sometimes underestimates
the target. Taking max(persistence, analogue) captures the seasonal peak when
the annual analogue is higher (e.g., spring value 266 predicting November peak 652),
while never going below the most recent observation. This repairs the long-lag
component without risking short-lag performance (which is unchanged).

Deviation from parent: The parent used the raw analogue value (or median fallback)
for long-lag cases. This implementation uses max(last_obs, analogue) so the
forecast is floored at the most recent observation, preventing underestimation
when the analogue is lower than current levels.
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
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: use persistence (last observation)
        forecast = last_obs
    else:
        # Long lag: use max(persistence, annual analogue)
        lookup_date = target_end_date - pd.Timedelta(days=364)

        # Primary: exact date match
        exact_match = df[df["date"] == lookup_date]

        if len(exact_match) > 0:
            analogue = float(exact_match.iloc[0]["admissions"])
            forecast = max(last_obs, analogue)
        else:
            # Fallback: search +/-14 days for nearest available date
            lower = lookup_date - pd.Timedelta(days=14)
            upper = lookup_date + pd.Timedelta(days=14)
            mask = (df["date"] >= lower) & (df["date"] <= upper)
            candidates = df[mask].copy()

            if len(candidates) > 0:
                candidates["distance"] = (candidates["date"] - lookup_date).abs()
                candidates = candidates.sort_values("distance")
                analogue = float(candidates.iloc[0]["admissions"])
                forecast = max(last_obs, analogue)
            else:
                # No analogue found within search window: use persistence
                forecast = last_obs

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```