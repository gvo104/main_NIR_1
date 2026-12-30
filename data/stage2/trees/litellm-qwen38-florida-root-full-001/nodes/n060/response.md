

```python
"""
Short-lead persistence with stale seasonal fallback for weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for issue_date and target_end_date. Read ./input/history.csv, parse dates,
   keep only rows with date <= issue_date, and sort ascending.
2. If no rows remain, write 0.0 and exit.
3. Let last_date and last_value be the final row. Compute lag_days = max(0, (target_end_date - last_date).days).
4. If lag_days <= 28 (short-lead branch): prediction = last_value (persistence).
   If last_value is not finite or negative, use the median of admissions.
5. Otherwise (stale branch): find the history row closest to target_end_date - 364 days within 21 days
   (earliest date on a tie). If none, try target_end_date - 728 days within 21 days (same tie rule).
   If still none, use the median of admissions.
6. Final guard: if prediction is not finite or negative, replace with median if available, else 0.0.
7. Write {"prediction": float} to ./working/prediction.json.

Rationale: The validation set contains 28 origins with a 14-day latest-observation-to-target lag where
persistence (last_value) is the strongest signal. For the remaining 7 stale origins (lag up to 203 days),
the prior-year same-calendar-week value provides a reasonable seasonal anchor. This avoids the smoothing
bias of EWMA/seasonal-ratio approaches that under-predict abrupt seasonal onsets.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Step 1: Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter: keep only rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df.sort_values("date").reset_index(drop=True)

    # Step 2: If empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Step 3: Last row
    last_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # Compute lag_days
    lag_days = max(0, (target_end_date - last_date).days)

    if lag_days <= 28:
        # Step 4: Short-lead persistence
        if np.isfinite(last_value) and last_value >= 0:
            prediction = last_value
        else:
            prediction = float(df["admissions"].median())
    else:
        # Step 5: Stale seasonal fallback
        prediction = None

        # Try target_end_date - 364 days within 21 days
        target_analogue = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_analogue).abs()
        mask = diffs <= pd.Timedelta(days=21)
        if mask.any():
            candidates = df[mask].copy()
            candidates["abs_diff"] = (candidates["date"] - target_analogue).abs()
            min_diff = candidates["abs_diff"].min()
            tied = candidates[candidates["abs_diff"] == min_diff]
            best = tied.sort_values("date").iloc[0]
            prediction = float(best["admissions"])

        # If none, try target_end_date - 728 days within 21 days
        if prediction is None:
            target_analogue2 = target_end_date - pd.Timedelta(days=728)
            diffs2 = (df["date"] - target_analogue2).abs()
            mask2 = diffs2 <= pd.Timedelta(days=21)
            if mask2.any():
                candidates = df[mask2].copy()
                candidates["abs_diff"] = (candidates["date"] - target_analogue2).abs()
                min_diff = candidates["abs_diff"].min()
                tied = candidates[candidates["abs_diff"] == min_diff]
                best = tied.sort_values("date").iloc[0]
                prediction = float(best["admissions"])

        # If still none, use median
        if prediction is None:
            prediction = float(df["admissions"].median())

    # Step 6: Final guard
    if not np.isfinite(prediction) or prediction < 0:
        if len(df["admissions"]) > 0:
            prediction = float(df["admissions"].median())
        else:
            prediction = 0.0

    # Step 7: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```