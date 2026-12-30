

```python
"""
Tail-Ratio Calibration for Long Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  Damped seasonal ratio (same as parent):
  1. analogue_at_target = admissions of observation closest to (target_end_date - 365d)
  2. analogue_at_last = admissions of observation closest to (last_date - 365d)
  3. If analogue_at_last > 5:
       ratio = analogue_at_target / analogue_at_last
       prediction = last_obs * (1 + 0.5 * (ratio - 1))
  4. If analogue_at_last <= 5:
       prediction = analogue_at_target

- For target_lag_days > 30 (long lag):
  1. current_season = rows where date >= (last_date.year-1)-10-01 and date <= last_date
  2. last_4 = last 4 rows of current_season
  3. For each of the 4 dates in last_4, find the observation in history closest to (date - 365d);
     collect their admissions as last_year_4
  4. denom = mean(last_year_4); if denom > 5: calibration = mean(last_4_admissions)/denom,
     else calibration = 1.0
  5. analogue_at_target = closest obs to (target_end_date - 365d)
  6. prediction = analogue_at_target * calibration
  Fallback: if current_season has < 4 rows, use parent's peak-to-peak calibration.

- Clamp to max(0, prediction); if not finite, set to 0.0.

Rationale:
The parent's peak-to-peak calibration uses a single potentially outlier peak week.
The tail-ratio uses the mean of the last 4 weeks of the current season relative to
the corresponding 4 weeks from the prior season, yielding a more stable calibration
that reflects the season's recent trajectory. This should reduce MAE on the 7
long-lag origins (161-203 day gaps) where the season is in its decline phase.

Check trace (n075):
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 days > 30
  current_season_start = 2023-10-01, current_season_end = 2024-04-27
  last_4 dates: 2024-04-06(182), 2024-04-13(186), 2024-04-20(122), 2024-04-27(86)
  mean(last_4) = 144
  last_year_4: closest obs to 2023-04-06, 2023-04-13, 2023-04-20, 2023-04-27
  (2023-04-29 with 19 is closest to 2023-04-27)
  denom = mean of those 4 values (should be > 5 given the season data)
  calibration = 144 / denom
  analogue_at_target: closest to 2023-11-16 -> 2023-11-18 (72)
  prediction = 72 * calibration
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date):
        """Return the admission value of the observation closest to target_date."""
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: damped seasonal ratio
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            # Small denominator fallback
            prediction = analogue_at_target
    else:
        # Long lag (> 30 days): tail-ratio calibrated analogue
        current_season_start = pd.Timestamp(year=last_date.year - 1, month=10, day=1)
        current_season_end = last_date

        current_season_mask = (df["date"] >= current_season_start) & (
            df["date"] <= current_season_end
        )
        current_season_rows = df[current_season_mask].reset_index(drop=True)

        if len(current_season_rows) >= 4:
            # Tail-ratio calibration
            last_4 = current_season_rows.tail(4)
            last_4_dates = last_4["date"].tolist()
            last_4_admissions = last_4["admissions"].astype(float).tolist()

            # Find corresponding last-year observations
            last_year_4 = []
            for d in last_4_dates:
                target_d = d - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_d).abs()
                idx = date_diffs.idxmin()
                last_year_4.append(float(df["admissions"].iloc[idx]))

            denom = float(np.mean(last_year_4))
            if denom > 5:
                calibration = float(np.mean(last_4_admissions)) / denom
            else:
                calibration = 1.0
        else:
            # Fallback: peak-to-peak (parent logic)
            last_year_season_start = current_season_start - pd.Timedelta(days=365)
            last_year_season_end = current_season_end - pd.Timedelta(days=365)

            last_year_mask = (df["date"] >= last_year_season_start) & (
                df["date"] <= last_year_season_end
            )
            last_year_rows = df[last_year_mask]

            if len(current_season_rows) > 0 and len(last_year_rows) > 0:
                current_peak = float(current_season_rows["admissions"].max())
                last_year_peak = float(last_year_rows["admissions"].max())
                if last_year_peak > 5:
                    calibration = current_peak / last_year_peak
                else:
                    calibration = 1.0
            else:
                calibration = 1.0

        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        prediction = analogue_at_target * calibration

    # Ensure finite and nonnegative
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