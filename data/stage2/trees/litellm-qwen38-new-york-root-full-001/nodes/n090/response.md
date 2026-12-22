

```python
#!/usr/bin/env python3
"""
Zero-guarded capped short-lag ratio for weekly NY flu admissions.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value
  by a guarded and capped ratio of this year's most recent week to last year's
  same-week value.

  prediction = S_target * (w * r + (1 - w))

  where:
    recent_level = float(df['admissions'].iloc[-1])  (single most recent week)
    S_target     = admissions of row closest to (target_end_date - 364 days)
    S_recent     = admissions of row closest to (last_date - 364 days)
    r            = clip(recent_level / S_recent, 0.25, 3.0)
    w            = 0.6 if S_recent < 10 else 1.0

  Zero guards:
    - If S_target <= 0: pred = recent_level if recent_level > 0 else 0
    - If S_recent <= 0: pred = S_target
    - If recent_level == 0: pred = 0.5 * S_target

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive — the
  observation closest to target_end_date - 364 days.

Fallbacks:
- Empty history: prediction = 0.
- Non-finite values replaced with 0.
- Prediction clamped to >= 0.

Deviation from parent (n009): The parent used an unguarded ratio which could
return 0 when recent_level is 0, or overreact when S_recent is tiny. This
implementation adds zero guards, a ratio cap [0.25, 3.0], and a damping weight
w=0.6 when S_recent < 10 to stabilize predictions on sparse recent weeks.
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

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        weeks_ahead = (target_end_date - last_date).days / 7.0

        if weeks_ahead > 4:
            # Long-lag: seasonal naive — closest observation to same week last year
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])
        else:
            # Short-lag: zero-guarded capped seasonal ratio
            recent_level = float(df["admissions"].iloc[-1])

            # S_target: admissions of row closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_target = (df["date"] - target_last_year).abs()
            idx_target = diffs_target.idxmin()
            S_target = float(df["admissions"].iloc[idx_target])

            # S_recent: admissions of row closest to last_date - 364 days
            recent_last_year = last_date - pd.Timedelta(days=364)
            diffs_recent = (df["date"] - recent_last_year).abs()
            idx_recent = diffs_recent.idxmin()
            S_recent = float(df["admissions"].iloc[idx_recent])

            # Zero guards and capped ratio
            if S_target <= 0:
                prediction = recent_level if recent_level > 0 else 0.0
            elif S_recent <= 0:
                prediction = S_target
            elif recent_level == 0:
                prediction = 0.5 * S_target
            else:
                r = recent_level / S_recent
                r = np.clip(r, 0.25, 3.0)
                w = 0.6 if S_recent < 10 else 1.0
                prediction = S_target * (w * r + (1.0 - w))

    # Replace non-finite values
    if not np.isfinite(prediction):
        prediction = 0.0

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```