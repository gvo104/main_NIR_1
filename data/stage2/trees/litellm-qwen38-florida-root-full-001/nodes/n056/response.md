

```python
"""
Multi-week smoothed annual analogue blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Read history.csv and task.json.
2. Compute analogue_date = target_end_date - 364 days (preserving day-of-week).
3. Find all rows in history where |date - analogue_date| <= 14 days.
   - If 2+ rows: smoothed_analogue = mean of their admissions values.
   - If exactly 1 row: smoothed_analogue = that row's value.
   - If 0 rows within 14 days, expand to 21 days and use the closest row.
   - If 0 rows within 21 days: fall back to persistence.
4. Compute lag_days = (target_end_date - last_obs_date).days.
5. Blend based on lag:
   - Short lag (<= 28 days): 0.7 * persistence + 0.3 * smoothed_analogue
   - Long lag (> 28 days): 0.1 * persistence + 0.9 * smoothed_analogue
6. Clip to >= 0, check finite.

Applicability: Averaging 2-3 weeks centered on the analogue date reduces variance
in the seasonal signal. When a single week is an outlier (spike or dip), the
smoothed analogue provides a more representative seasonal level. This is expected
to lower MAE primarily in short-lag origins where the analogue contributes 30%
of the forecast, and in long-lag origins where it contributes 90%.

Deviation from parent: Replaced the single-point analogue with a multi-week
smoothed analogue (mean of rows within 14 days of analogue_date), which reduces
sensitivity to single-week outliers in the prior year's data.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Fallback: insufficient history
    if n_rows < 2:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 2: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 3: Persistence
    persistence = float(df["admissions"].iloc[-1])

    # Step 4: Multi-week smoothed annual analogue
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Compute absolute day differences from analogue_date
    date_diffs_days = (df["date"] - analogue_date).abs().dt.days

    # Primary window: within 14 days
    mask_14 = date_diffs_days <= 14
    candidates_14 = df[mask_14]

    if len(candidates_14) >= 2:
        smoothed_analogue = float(candidates_14["admissions"].mean())
    elif len(candidates_14) == 1:
        smoothed_analogue = float(candidates_14["admissions"].iloc[0])
    else:
        # Expand to 21 days
        mask_21 = date_diffs_days <= 21
        candidates_21 = df[mask_21]
        if len(candidates_21) >= 1:
            # Use the closest row
            closest_idx = int(date_diffs_days[mask_21].idxmin())
            smoothed_analogue = float(df.loc[closest_idx, "admissions"])
        else:
            # No analogue available, fall back to persistence
            prediction = persistence
            prediction = max(0.0, prediction)
            if not np.isfinite(prediction):
                prediction = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

    # Step 5: Blend based on lag
    if lag_days <= 28:
        prediction = 0.7 * persistence + 0.3 * smoothed_analogue
    else:
        prediction = 0.1 * persistence + 0.9 * smoothed_analogue

    # Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, persistence)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```