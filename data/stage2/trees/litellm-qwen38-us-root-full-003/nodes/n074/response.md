

```python
#!/usr/bin/env python3
"""
Pure Persistence for All Origins: weekly US influenza hospital admissions.

Mechanism:
- Read history.csv, sort by date.
- If no rows, predict 0.0.
- Otherwise, prediction = float(last row admissions value).
- Clamp to max(0, prediction).
- No branching on gap_days. No seasonal ratio. No trend extrapolation.

Rationale:
The parent (n036) used a bounded seasonal ratio on long-lag origins (>28 days
gap) and persistence on short-lag origins, achieving MAE 6621.54. The pure
persistence baseline (n000) achieved MAE 6332.71. Since the only structural
difference is the long-lag seasonal ratio branch (7 origins), removing it and
using persistence for all 35 origins is expected to reduce MAE by eliminating
the net-negative scaling on those 7 origins.

Control check:
For the supplied control input (issue_date 2024-11-06, target_end_date
2024-11-16, 83 history rows), the last observation is 2024-04-27 with
admissions=2337. The prediction is 2337.0, matching the expected check.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json to confirm it exists
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    # Read history
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    else:
        prediction = float(history["admissions"].iloc[-1])

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```