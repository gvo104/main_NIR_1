"""
Trend-projected ratio-adjusted annual analogue for short-lag, windowed annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag):
  (a) Find observation nearest to (last_obs_date - 365 days) -> base_last_year
  (b) Find observation nearest to (target_end_date - 365 days) -> analogue
  (c) Compute a linear trend projection:
      - Take the last min(6, len(series)) observations
      - If n >= 3, fit OLS y = a*x + b with x = [0, 1, ..., n-1]
      - Project to x_target = (target_end_date - first_of_window_date).days / 7.0
      - projected = max(0, a * x_target + b)
      - If n < 3, projected = last_obs_value
  (d) If base_last_year >= 10: ratio = projected / base_last_year; prediction = analogue * ratio
      Else: prediction = last_obs_value (persistence fallback)
  (e) Cap: prediction = min(prediction, 3.0 * max(analogue, 1.0))
  (f) Floor: prediction = max(prediction, 0.0)
- If lag_days > 30 (long-lag):
  Use windowed annual analogue: average of observations within +/-14 days of (target_end_date - 365).
  Fallback to nearest single observation if window is empty; fallback to 0 if no history.

Deviations from parent: The numerator in the year-over-year ratio is replaced from last_obs_value
to a linear trend projection of the last 6 observations evaluated at the target date. This captures
seasonal momentum (e.g., accelerating influenza onset) that the parent's static last-observation
ratio underestimates. When the season is ramping up, the projected value exceeds the last
observation, yielding a higher ratio and a more accurate prediction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        last_obs_value = float(series.iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: trend-projected ratio-adjusted annual analogue
            # (a) base_last_year: observation nearest to last_obs_date - 365 days
            base_target = last_obs_date - pd.Timedelta(days=365)
            base_idx = series.index.get_indexer([base_target], method="nearest")[0]
            base_last_year = float(series.iloc[base_idx])

            # (b) analogue: observation nearest to target_end_date - 365 days
            analogue_target = target_end_date - pd.Timedelta(days=365)
            analogue_idx = series.index.get_indexer(
                [analogue_target], method="nearest"
            )[0]
            analogue = float(series.iloc[analogue_idx])

            # (c) Compute trend projection
            window_size = min(6, len(series))
            window = series.iloc[-window_size:]
            n = len(window)

            if n >= 3:
                x = np.arange(n, dtype=float)
                y = window.values.astype(float)
                # OLS: y = a*x + b
                x_mean = x.mean()
                y_mean = y.mean()
                ss_xx = np.sum((x - x_mean) ** 2)
                ss_xy = np.sum((x - x_mean) * (y - y_mean))
                if ss_xx > 0:
                    a = ss_xy / ss_xx
                    b = y_mean - a * x_mean
                else:
                    a = 0.0
                    b = y_mean

                first_of_window_date = window.index[0]
                x_target = (target_end_date - first_of_window_date).days / 7.0
                projected = max(0.0, a * x_target + b)
            else:
                # n < 3: fallback to last observation value
                projected = last_obs_value

            # (d) Compute prediction
            if base_last_year >= 10:
                ratio = projected / base_last_year
                prediction = analogue * ratio
            else:
                # Denominator too small, fallback to persistence
                prediction = last_obs_value

            # (e) Cap: looser bound of 3x analogue
            prediction = min(prediction, 3.0 * max(analogue, 1.0))
            # (f) Floor
            prediction = max(prediction, 0.0)
        else:
            # Long-lag: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)
            window_start = analogue_target - pd.Timedelta(days=14)
            window_end = analogue_target + pd.Timedelta(days=14)

            mask = (series.index >= window_start) & (series.index <= window_end)
            windowed = series[mask]

            if len(windowed) > 0:
                prediction = float(windowed.mean())
            else:
                # Fallback to nearest single observation
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    prediction = float(series.iloc[idx])
                else:
                    prediction = 0.0

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
