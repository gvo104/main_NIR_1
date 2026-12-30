"""
Trend-extrapolated year-over-year ratio for short-lag, windowed annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag):
  (1) For the last min(4, n) observations, compute ratio_i = value_i / value_nearest(date_i - 365 days).
      Exclude any point where the denominator < 5.
  (2) If fewer than 2 valid ratios, fall back to the parent's single-point ratio
      (last_obs / base_last_year, with persistence fallback if base_last_year < 10).
  (3) Fit a linear regression to the valid ratios (x = sequential week index 0..k-1, y = ratio_i).
  (4) Extrapolate the fitted line to the target week index = (k-1) + lag_days/7.
  (5) If extrapolated ratio < 0, clip to 0.
  (6) Compute analogue as the observation nearest to target_end_date - 365 days.
  (7) prediction = extrapolated_ratio * analogue.
  (8) Apply a soft upper bound: prediction = min(prediction, 3.0 * analogue).
  (9) Floor at 0.
- If lag_days > 30 (long-lag):
  Use the parent's windowed annual analogue (mean of observations within +/-14 days of
  target_end_date - 365). Fallback to nearest single observation if window is empty.

Fallback: if history has fewer than 8 rows, output 0.

Deviations from plan: The target week index is computed as (k-1) + lag_days/7 rather than
simply k, to correctly account for the actual temporal distance between the last observation
and the target date in weeks. The direction's parenthetical "(k, which is 2 weeks after the
last observation for a 14-day lag)" is interpreted as the target being lag_days/7 weeks
beyond the last valid ratio point.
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

    if len(series) < 8:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        last_obs_value = float(series.iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: trend-extrapolated year-over-year ratio
            n_recent = min(4, len(series))
            recent = series.iloc[-n_recent:]

            # Step 1: Compute valid ratios
            valid_ratios = []
            for i in range(n_recent):
                obs_date = recent.index[i]
                obs_value = float(recent.iloc[i])
                year_ago_target = obs_date - pd.Timedelta(days=365)
                idx = series.index.get_indexer([year_ago_target], method="nearest")[0]
                if idx >= 0:
                    base_value = float(series.iloc[idx])
                    if base_value >= 5:
                        valid_ratios.append(obs_value / base_value)

            if len(valid_ratios) >= 2:
                # Steps 3-4: Fit linear regression and extrapolate
                k = len(valid_ratios)
                x = np.arange(k, dtype=float)
                y = np.array(valid_ratios, dtype=float)

                # Linear regression: y = a + b*x
                coeffs = np.polyfit(x, y, 1)
                b = coeffs[0]
                a = coeffs[1]

                # Target index: (k-1) + lag_days/7
                target_x = (k - 1) + lag_days / 7.0
                extrapolated_ratio = a + b * target_x

                # Step 5: Clip to 0
                extrapolated_ratio = max(0.0, extrapolated_ratio)

                # Step 6: Analogue
                analogue_target = target_end_date - pd.Timedelta(days=365)
                analogue_idx = series.index.get_indexer(
                    [analogue_target], method="nearest"
                )[0]
                analogue = float(series.iloc[analogue_idx])

                # Step 7: Prediction
                prediction = extrapolated_ratio * analogue

                # Step 8: Soft upper bound
                prediction = min(prediction, 3.0 * analogue)

                # Step 9: Floor
                prediction = max(prediction, 0.0)
            else:
                # Step 2: Fallback to parent's single-point ratio
                base_target = last_obs_date - pd.Timedelta(days=365)
                base_idx = series.index.get_indexer([base_target], method="nearest")[0]
                base_last_year = float(series.iloc[base_idx])

                if base_last_year >= 10:
                    ratio = last_obs_value / base_last_year
                    analogue_target = target_end_date - pd.Timedelta(days=365)
                    analogue_idx = series.index.get_indexer(
                        [analogue_target], method="nearest"
                    )[0]
                    analogue = float(series.iloc[analogue_idx])
                    prediction = analogue * ratio
                    # Parent's cap
                    prediction = min(prediction, max(last_obs_value, analogue))
                else:
                    # Persistence fallback
                    prediction = last_obs_value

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
