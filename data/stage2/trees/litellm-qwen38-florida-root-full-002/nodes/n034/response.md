

```python
#!/usr/bin/env python3
"""
Current-level scaled prior-year target for short-lag origins with prior-year anchor for long lags.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28 (short-lag regime):
  - Find A_t: admissions at history date closest to (target_end_date - 364 days), within 7 days
  - Find A_l: admissions at history date closest to (last_date - 364 days), within 7 days
  - If both A_t and A_l are finite and > 0:
    - ratio = last_value / A_l, clamped to [0.5, 2.0]
    - prediction = A_t * (1 + 0.5 * (ratio - 1))
  - If A_l is missing or zero: use A_t if valid, else last_value
  - If A_t is missing or zero: use last_value
- If lag_days > 28 (long-lag regime):
  - Find nearest history date to (target_end_date - 365 days), within 28 days
  - If found: use that admissions value
  - Otherwise: prediction = last_value

Applicability: At 14-day lead times, the prior-year target week gives the seasonal level
while the current last observation gives the current season level. Scaling the prior-year
target by a damped current/prior-year last-week ratio makes the forecast depend on both
the specific target week's seasonal level and the current season's relative intensity.

Deviation from parent: The parent used last_value as the base scaled by A_t/A_l ratio.
This implementation uses A_t (prior-year target week) as the base, scaled by last_value/A_l
ratio. This better captures the seasonal level of the target week while adjusting for
current-season intensity relative to the prior-year same period.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value at the history date closest to target_date,
    accepting only dates within max_days. Returns None if no suitable date found."""
    if df.empty:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        val = df["admissions"].iloc[closest_idx]
        if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
            return float(val)
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Sort by date and retain only finite nonnegative admissions
        df = df.sort_values("date").reset_index(drop=True)
        df = df[
            df["admissions"].apply(
                lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            )
        ].reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # If target_end_date is not after last_date, just use last_value
            if target_end_date <= last_date:
                prediction = last_value
            else:
                lag_days = (target_end_date - last_date).days

                if lag_days <= 28:
                    # Short-lag regime: current-level scaled prior-year target
                    target_prior = target_end_date - timedelta(days=364)
                    last_prior = last_date - timedelta(days=364)

                    A_t = find_nearest_value(df, target_prior, max_days=7)
                    A_l = find_nearest_value(df, last_prior, max_days=7)

                    if A_t is None or A_t <= 0:
                        # A_t missing or zero: use last_value
                        prediction = last_value
                    elif A_l is None or A_l <= 0:
                        # A_l missing or zero: use A_t if valid, else last_value
                        prediction = A_t
                    else:
                        # Both valid: compute ratio and scale
                        ratio = last_value / A_l
                        # Clamp ratio to [0.5, 2.0]
                        ratio = max(0.5, min(2.0, ratio))
                        prediction = A_t * (1.0 + 0.5 * (ratio - 1.0))
                else:
                    # Long-lag regime: prior-year anchor
                    target_prior = target_end_date - timedelta(days=365)
                    date_diffs = (df["date"] - target_prior).abs()
                    min_diff = date_diffs.min()

                    if min_diff <= timedelta(days=28):
                        closest_idx = date_diffs.idxmin()
                        val = df["admissions"].iloc[closest_idx]
                        if (
                            isinstance(val, (int, float))
                            and math.isfinite(val)
                            and val >= 0
                        ):
                            prediction = float(val)
                        else:
                            prediction = last_value
                    else:
                        prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```