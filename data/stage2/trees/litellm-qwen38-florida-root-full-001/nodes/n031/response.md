

```python
"""
Peak-season window average analogue for weekly Florida influenza hospital
admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (persistence).
- If gap > 60 days (long-lag), compute analogue_center = target_end_date - 364 days.
  Select all history rows with dates in [analogue_center - 42 days, analogue_center + 42 days].
  If count >= 2, set analogue_value = mean of their admissions.
  If count < 2, fall back to the single closest observation to analogue_center (if within 14 days).
  If no observations within 14 days of analogue_center, use median of all history as ultimate fallback.
  Blend: prediction = 0.50 * last_value + 0.50 * analogue_value.
- Clamp to >= 0.

Rationale: A single-point annual analogue is subject to week-to-week noise in flu
admissions. Averaging all observations within a 12-week window centered on the
analogue date captures the robust seasonal level while smoothing stochastic
variation, reducing variance in the long-lag forecast.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history has fewer than 2 rows, use the single value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value
        prediction = last_value
    else:
        # Long lag: window average analogue
        analogue_center = target_end_date - pd.Timedelta(days=364)
        window_start = analogue_center - pd.Timedelta(days=42)
        window_end = analogue_center + pd.Timedelta(days=42)

        # Select rows within the 12-week window
        mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        window_rows = df[mask]

        if len(window_rows) >= 2:
            # Use mean of all observations in the window
            analogue_value = float(window_rows["admissions"].mean())
        elif len(window_rows) == 1:
            # Single observation in window: check if within 14 days of centre
            single_date = window_rows.iloc[0]["date"]
            diff_days = abs((single_date - analogue_center).days)
            if diff_days <= 14:
                analogue_value = float(window_rows.iloc[0]["admissions"])
            else:
                # Ultimate fallback: median of all history
                analogue_value = float(np.median(df["admissions"].values))
        else:
            # No observations in window: find closest to analogue_center
            date_diffs = (df["date"] - analogue_center).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs[idx].days
            if min_diff_days <= 14:
                analogue_value = float(df.iloc[idx]["admissions"])
            else:
                # Ultimate fallback: median of all history
                analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.50 * last_value + 0.50 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```