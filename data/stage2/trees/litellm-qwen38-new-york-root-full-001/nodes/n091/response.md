

```python
#!/usr/bin/env python3
"""
Recency-weighted multi-season long-lag anchor for weekly NY flu admissions.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Single-week seasonal ratio (same as parent).
  prediction = S_target * (recent_level / S_recent)
  where recent_level = last observation, S_target = closest to target_end_date - 364d,
  S_recent = closest to last_date - 364d.

- For long-lag origins (weeks_ahead > 4): Collect up to 3 prior-season anchors at
  target_end_date - k years (k=1,2,3). For each k, find the closest history date
  within 14 days. Assign recency weights [2, 1, 1] for k=1,2,3 respectively.
  The prediction is the weighted average of available anchors.
  - If no anchors: prediction = mean of all admissions.
  - If one anchor: prediction = that value (reduces to parent behavior).
  - If multiple: weighted average with weights [2,1,1] in k order, normalized.

Rationale: For long-lag origins (target 23-29 weeks beyond last observation),
calendar seasonality is the strongest signal. The parent uses only the single
prior-year target-week value, which is high-variance. Recency-weighted averaging
of all available prior-season target-week values should reduce variance and MAE
on the long-lag origins, while degrading gracefully to the parent when only one
anchor exists.

Deviation from parent: The parent uses only k=1 for long-lag. This extends to
k=1,2,3 with recency weighting to reduce variance across seasons.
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
            # Long-lag: recency-weighted multi-season anchor
            anchors = []
            for k in [1, 2, 3]:
                anchor_date = target_end_date - pd.DateOffset(years=k)
                diffs = (df["date"] - anchor_date).abs()
                idx = diffs.idxmin()
                if diffs[idx] <= pd.Timedelta(days=14):
                    anchors.append(float(df["admissions"].iloc[idx]))

            if len(anchors) == 0:
                # Fallback: mean of all admissions (0 if all zero)
                prediction = float(df["admissions"].mean())
            elif len(anchors) == 1:
                prediction = anchors[0]
            else:
                # Weights [2, 1, 1] in k order, use only as many as available
                weights = [2, 1, 1][:len(anchors)]
                prediction = sum(w * v for w, v in zip(weights, anchors)) / sum(weights)
        else:
            # Short-lag: seasonal ratio with single most recent week numerator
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

            # Apply ratio scaling
            if S_recent > 0:
                prediction = S_target * (recent_level / S_recent)
            else:
                # Fallback: pure seasonal naive
                prediction = S_target

    # Clamp to nonnegative, handle nonfinite
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```