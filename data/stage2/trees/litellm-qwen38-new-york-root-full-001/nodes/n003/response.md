

```python
#!/usr/bin/env python3
"""
Linear trend on last 6 weeks, clamped at zero.

Mechanism: Fit OLS (y = a + b*x, x=0..k-1) to the last min(6, n) observations.
Extrapolate to target_end_date via weeks_ahead = (target_end_date - last_date).days / 7.
prediction = a + b * (k - 1 + weeks_ahead), clamped to >= 0.

Fallback: If weeks_ahead > 4, use seasonal naive — the observation closest to
target_end_date minus 364 days (same weekday last year); if no history exists, use 0.

Applicability: Most useful in short-lag settings where recent observations show
a consistent directional trend (e.g., flu season onset) and the extrapolation
horizon is small. In long-lag settings the linear extrapolation is unreliable,
hence the seasonal naive fallback.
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

    n = len(df)
    last_date = df["date"].iloc[-1]
    weeks_ahead = (target_end_date - last_date).days / 7.0

    if weeks_ahead > 4:
        # Seasonal naive fallback: closest observation to same week last year
        if n > 0:
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])
        else:
            prediction = 0.0
    else:
        # Linear trend on last min(6, n) rows
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        if k >= 2:
            # OLS: np.polyfit returns [slope, intercept] for degree 1
            b, a = np.polyfit(x, y, 1)
            prediction = a + b * (k - 1 + weeks_ahead)
        else:
            # Single observation: use it directly
            prediction = y[0]

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```