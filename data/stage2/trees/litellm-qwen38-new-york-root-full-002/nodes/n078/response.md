

```python
"""
Single recent YoY ratio short-lag forecast.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
  a) Scan rows from the end backwards; for the first row whose date - 364 days
     has a history observation within 28 days with prior_value > 0, set
     ratio = row_value / prior_value.
  b) target_analogue = target_end_date - 364 days.
  c) If a history observation is within 28 days of target_analogue,
     forecast = ratio * analogue_value; otherwise forecast = last_value.
  d) If no valid ratio is found, forecast = last_value.
- If h > 4 (long-lag): use the nearest history observation to
  target_end_date - 364 days within 28 days; if none exists,
  forecast = median(admissions), or 0.0 if empty.
- Clip to 0.0 and write ./working/prediction.json deterministically.

Rationale: The most recent week's YoY ratio captures current-season intensity
better than averaging three recent weeks when h<=4, especially after a visible
jump. This is expected to reduce MAE on the 28 short-lag origins while
preserving the long-lag annual analogue path.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(dates, values, target_date, max_days=28):
    """Find the observation closest to target_date within max_days.

    Returns (value, found) where found is True if an observation within
    max_days exists.
    """
    date_diffs = (dates - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(values.iloc[idx]), True
    return None, False


def main():
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs = float(history["admissions"].iloc[-1])
        dates = history["date"]
        values = history["admissions"]

        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Short-lag: single most recent valid YoY ratio
            ratio = None

            # Scan from the end backwards to find first valid ratio
            for i in range(len(history) - 1, -1, -1):
                obs_date = dates.iloc[i]
                obs_val = float(values.iloc[i])
                prior_date = obs_date - pd.Timedelta(days=364)
                prior_val, prior_found = find_closest_obs(
                    dates, values, prior_date, max_days=28
                )
                if prior_found and prior_val > 0:
                    ratio = obs_val / prior_val
                    break

            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            analogue_val, analogue_found = find_closest_obs(
                dates, values, target_analogue_date, max_days=28
            )

            if ratio is not None and analogue_found:
                forecast = ratio * analogue_val
            else:
                forecast = last_obs
        else:
            # Long-lag: annual analogue
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (dates - target_analogue_date).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs.iloc[idx].days

            if min_diff_days > 28:
                forecast = float(np.median(values.values))
            else:
                forecast = float(values.iloc[idx])

    forecast = max(0.0, float(forecast))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```