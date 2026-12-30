"""
Weighted window with season-level scaling for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag): Use the parent's trend-extrapolated year-over-year ratio
  with linear regression on recent ratios and extrapolation to the target week.
- If lag_days > 30 (long-lag):
  (a) analogue_target = target_end_date - 365 days
  (b) Find all observations within +/-28 days of analogue_target
  (c) If none found, fall back to nearest single observation
  (d) Compute weighted mean: weight_i = 1.0 / (1.0 + abs(date_i - analogue_target).days / 7.0)
  (e) Season scaling: current_peak / last_year_peak, clipped to [0.5, 2.0]
      where current_peak = max of all available history,
      last_year_peak = max in observations within +/-90 days of analogue_target.
      If last_year_peak < 20, scale = 1.0.
  (f) prediction = weighted_mean * scale
- Floor at 0, ensure finite.
- Fallback: if history < 8 rows, output 0.

Deviations: None from the direction's implementation instructions. The wider +/-28-day
window with inverse-distance weighting reduces sensitivity to interannual timing shifts
in the seasonal peak, and the season-level scaling captures whether the current season
is overall stronger or weaker than last year.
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
            # Short-lag: trend-extrapolated year-over-year ratio (parent's approach)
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

                coeffs = np.polyfit(x, y, 1)
                b = coeffs[0]
                a = coeffs[1]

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
                # Step 2: Fallback to single-point ratio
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
                    prediction = min(prediction, max(last_obs_value, analogue))
                else:
                    # Persistence fallback
                    prediction = last_obs_value

                prediction = max(prediction, 0.0)
        else:
            # Long-lag: weighted window with season-level scaling
            analogue_target = target_end_date - pd.Timedelta(days=365)

            # (b) Find all observations within +/-28 days of analogue_target
            window_start = analogue_target - pd.Timedelta(days=28)
            window_end = analogue_target + pd.Timedelta(days=28)

            mask = (series.index >= window_start) & (series.index <= window_end)
            windowed = series[mask]

            if len(windowed) > 0:
                # (d) Compute weighted mean with inverse-distance weighting
                distances = (windowed.index - analogue_target).days.abs().astype(float)
                weights = 1.0 / (1.0 + distances / 7.0)
                weighted_mean = float(
                    np.sum(weights * windowed.values) / np.sum(weights)
                )
            else:
                # (c) Fallback: nearest single observation
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    weighted_mean = float(series.iloc[idx])
                else:
                    weighted_mean = 0.0

            # (e) Season scaling
            current_peak = float(series.max())

            # last_year_peak: max in observations within +/-90 days of analogue_target
            ly_window_start = analogue_target - pd.Timedelta(days=90)
            ly_window_end = analogue_target + pd.Timedelta(days=90)
            ly_mask = (series.index >= ly_window_start) & (
                series.index <= ly_window_end
            )
            ly_windowed = series[ly_mask]

            if len(ly_windowed) > 0:
                last_year_peak = float(ly_windowed.max())
            else:
                last_year_peak = 0.0

            if last_year_peak >= 20:
                scale = current_peak / last_year_peak
                scale = max(0.5, min(2.0, scale))
            else:
                scale = 1.0

            # (f) prediction = weighted_mean * scale
            prediction = weighted_mean * scale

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
