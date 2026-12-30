

```python
#!/usr/bin/env python3
"""
Stronger prior-year anchor for very long lags.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days > 150 (very long-lag):
  Find nearest history date to (target_end_date - 364 days);
  if within 14 days, use 0.4 * last_value + 0.6 * anchor; else persistence.
- If 28 < lag_days <= 150 (long-lag):
  Find nearest history date to (target_end_date - 364 days);
  if within 14 days, use 0.75 * last_value + 0.25 * anchor; else persistence.
- If lag_days <= 28 (short-lag):
  a) Find nearest history date to (last_observed_date - 364 days) -> prior_last_val
  b) Find nearest history date to (target_end_date - 364 days) -> prior_target_val
  c) If both within 14 days and prior_last_val > 0:
     r = last_value / prior_last_val
     seasonal_forecast = r * prior_target_val
     prediction = 0.8 * last_value + 0.2 * seasonal_forecast
  d) Fallback to persistence (last_value) if conditions not met.

Applicability: For very long-lag origins (>150 days), the last observation is
from a different influenza season (e.g., spring tail vs. winter peak) and has
very limited predictive value. The prior-year anchor is the only seasonally-
matched reference, so it should dominate more heavily (weight 0.6 vs 0.4).

Deviation: None from the selected direction.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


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

            lag_days = (target_end_date - last_date).days

            if lag_days > 150:
                # Very long-lag regime: stronger prior-year anchor
                target_prior = target_end_date - timedelta(days=364)
                target_prior_ts = pd.Timestamp(target_prior)

                date_diffs = (df["date"] - target_prior_ts).abs()
                min_diff = date_diffs.min()

                if min_diff <= timedelta(days=14):
                    closest_idx = date_diffs.idxmin()
                    anchor = float(df["admissions"].iloc[closest_idx])
                    if math.isfinite(anchor):
                        prediction = 0.4 * last_value + 0.6 * anchor
                    else:
                        prediction = last_value
                else:
                    prediction = last_value
            elif lag_days > 28:
                # Long-lag regime: damped prior-year anchor (parent logic)
                target_prior = target_end_date - timedelta(days=364)
                target_prior_ts = pd.Timestamp(target_prior)

                date_diffs = (df["date"] - target_prior_ts).abs()
                min_diff = date_diffs.min()

                if min_diff <= timedelta(days=14):
                    closest_idx = date_diffs.idxmin()
                    anchor = float(df["admissions"].iloc[closest_idx])
                    if math.isfinite(anchor):
                        prediction = 0.75 * last_value + 0.25 * anchor
                    else:
                        prediction = last_value
                else:
                    prediction = last_value
            else:
                # Short-lag regime: seasonal ratio adjustment
                prior_last_target = last_date - timedelta(days=364)
                prior_last_target_ts = pd.Timestamp(prior_last_target)
                date_diffs_last = (df["date"] - prior_last_target_ts).abs()
                min_diff_last = date_diffs_last.min()

                prior_target_target = target_end_date - timedelta(days=364)
                prior_target_target_ts = pd.Timestamp(prior_target_target)
                date_diffs_target = (df["date"] - prior_target_target_ts).abs()
                min_diff_target = date_diffs_target.min()

                if min_diff_last <= timedelta(days=14) and min_diff_target <= timedelta(
                    days=14
                ):
                    closest_last_idx = date_diffs_last.idxmin()
                    prior_last_val = float(df["admissions"].iloc[closest_last_idx])

                    closest_target_idx = date_diffs_target.idxmin()
                    prior_target_val = float(df["admissions"].iloc[closest_target_idx])

                    if prior_last_val > 0:
                        r = last_value / prior_last_val
                        seasonal_forecast = r * prior_target_val
                        prediction = 0.8 * last_value + 0.2 * seasonal_forecast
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