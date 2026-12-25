

```python
"""
Single-point seasonal anchor for long-lag origins.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = last observation value (persistence).
- If target_lag_days > 28 (long-lag): compute anchor = target_end_date - 364 days.
  Find the single row whose date is closest to the anchor (minimum absolute day difference).
  prediction = that row's admissions value.
  - If len(df) < 53: use day-of-year matching with ±14 day tolerance, select the single
    closest match; if no match, use overall mean.
- Fallback: if df is empty, prediction = 0.0.
- Enforce nonnegative and finite.

Applicability: For long-lag origins where the last observation is far from the target,
the single observation closest to the 52-week-ago anchor captures the sharp influenza
peak signal without dilution from adjacent off-peak weeks. For short-lag origins, the
most recent observation is the dominant signal.

Deviation from parent: The long-lag branch now uses the single closest observation
to the seasonal anchor instead of averaging a ±14-day window. The parent's wider
window (n011) produced no improvement over n004 (MAE 781.02 vs 781.01), suggesting
the window dilutes the sharp influenza peak signal by including rising or falling
weeks adjacent to the anchor.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag between last observation and target
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: persistence (last value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: single closest observation to 52-week-ago anchor
            anchor = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Find the single row closest to anchor
                date_diff_days = (df["date"] - anchor).dt.days.abs()
                closest_idx = date_diff_days.idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback for short history: day-of-year matching with ±14 day tolerance
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 14
                if mask.sum() > 0:
                    # Select the single closest match within the tolerance
                    closest_in_mask = doy_diff_wrapped[mask].idxmin()
                    prediction = float(df.loc[closest_in_mask, "admissions"])
                else:
                    prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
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