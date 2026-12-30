

```python
"""
Windowed annual analogue for long-lag, persistence for short-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30: use persistence (last observation value) since recent momentum
  is the best signal when we're close to the target date.
- If lag_days > 30: use a windowed annual analogue:
  (a) Compute analogue_target = target_end_date - 365 days.
  (b) Find all observations within ±14 days of analogue_target.
  (c) If at least one observation exists in the window, prediction = mean of those values.
  (d) If no observations in the window, fall back to the single nearest observation
      to analogue_target.
  (e) If history is empty: prediction = 0.

Rationale: A single annual analogue point is noisy and may fall on a rising or falling
edge of the seasonal curve. Averaging all observations within ±14 days of (target_end_date - 365)
reduces variance and better represents the true seasonal level at that time of year,
especially when the season is in transition.

Repair note: The parent used (series.index - analogue_target).abs() which raises
AttributeError because TimedeltaIndex lacks .abs() in the sandbox pandas version.
Fixed by converting to numpy datetime64 arrays before subtraction and using np.abs(),
which operates element-wise on timedelta64 arrays.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    # Fallback: empty series
    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: persistence (last observation captures recent momentum)
            prediction = float(series.iloc[-1])
        else:
            # Long-lag: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)

            # Convert to numpy datetime64 for robust abs comparison
            idx_np = series.index.to_numpy()
            at_np = np.datetime64(analogue_target)
            window_mask = np.abs(idx_np - at_np) <= np.timedelta64(14, "D")
            window_values = series[window_mask]

            if len(window_values) >= 1:
                # Mean of all observations in the window
                prediction = float(window_values.mean())
            else:
                # Fallback: single nearest observation to analogue_target
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    prediction = float(series.iloc[idx])
                else:
                    prediction = 0.0

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```