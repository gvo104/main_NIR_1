

```python
"""
Short-lag: 2-week mean; Long-lag: median of ±14-day window around 364-day anchor.

Mechanism:
- Read ./input/task.json for issue_date and target_end_date.
- Read ./input/history.csv, keep rows with date <= issue_date, sort by date.
- If no rows remain, prediction = 0.
- Compute lag_days = (target_end_date - last_observed_date).days.
- Short-lag (lag_days <= 60): prediction = mean of the last two admissions values
  (reduces sensitivity to single-week reporting noise such as holiday undercounts
  or data revision spikes while preserving the seasonal trend signal).
  If only one observation is available, use that single value.
- Long-lag (lag_days > 60): anchor = target_end_date - 364 days. Find ALL observations
  within ±14 days of anchor. If count >= 2, prediction = median of their admissions.
  If count == 1, prediction = that single value. If count == 0, expand to ±28 days
  and apply the same logic.
- Fallbacks (in order): median admissions in target month of previous year;
  median of all admissions; 0.
- Final clamp to >= 0, replace non-finite with 0.

Deviation from parent: The short-lag branch now uses the mean of the last two
released weeks instead of the raw last value (persistence). This is motivated by
the observation that weekly influenza admissions can exhibit large week-over-week
jumps due to reporting artifacts (e.g., 15 -> 55 in one week), and averaging
smooths such noise while retaining the seasonal signal.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.to_datetime(task["issue_date"])
    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        dates = df["date"]
        values = df["admissions"].values.astype(float)
        last_date = dates.iloc[-1]

        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: mean of last two admissions values
            if len(df) >= 2:
                prediction = float(np.mean(values[-2:]))
            else:
                prediction = float(values[-1])
        else:
            # LONG-LAG: median of ±14-day window around 364-day anchor
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            prediction = None

            # Try within ±14 days first
            mask_14 = date_diff <= pd.Timedelta(days=14)
            if mask_14.any():
                window_values = df.loc[mask_14, "admissions"].values.astype(float)
                if len(window_values) >= 2:
                    prediction = float(np.median(window_values))
                elif len(window_values) == 1:
                    prediction = float(window_values[0])

            # Try within ±28 days if ±14 yielded nothing
            if prediction is None:
                mask_28 = date_diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    window_values = df.loc[mask_28, "admissions"].values.astype(float)
                    if len(window_values) >= 2:
                        prediction = float(np.median(window_values))
                    elif len(window_values) == 1:
                        prediction = float(window_values[0])

            if prediction is None:
                # Fallback: median admissions in target month of previous year
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1

                mask_month_prev = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month_prev.any():
                    prediction = float(df.loc[mask_month_prev, "admissions"].median())
                else:
                    # Fallback: median of all admissions
                    prediction = float(np.median(values))

    # Clamp to nonnegative and ensure finite
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```