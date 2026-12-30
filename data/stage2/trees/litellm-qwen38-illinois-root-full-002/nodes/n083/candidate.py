"""
Trend and annual-analogue blend for short-lag, windowed annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag):
  (1) trend_component: OLS linear regression on last min(6, n) observations,
      extrapolated to target_end_date, floored at 0.
      Fallback if n < 2: use last observation value.
  (2) analogue_component: mean of all observations within ±14 days of
      (target_end_date - 365). Fallback if none in window: nearest observation.
      If no observations at all: 0.
  (3) If analogue_component available: prediction = 0.5 * trend + 0.5 * analogue.
      Otherwise: prediction = trend_component.
  (4) Floor at 0.
- If lag_days > 30 (long-lag): windowed annual analogue (same as parent).

Rationale: Blending recent trend with the annual analogue provides both momentum
and a seasonal-level anchor, reducing error at the start of flu season (where
pure trend may under-predict the eventual peak level) and at the end (where
pure trend may over-shoot the decline).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: blend trend and annual analogue
            n = len(series)

            # (1) Trend component: OLS on last min(6, n) observations
            if n < 2:
                trend_component = float(series.iloc[-1])
            else:
                k = min(6, n)
                recent = series.iloc[-k:]
                # x = days from first recent observation
                x = np.array(
                    [(d - recent.index[0]).days for d in recent.index], dtype=float
                )
                y = recent.values.astype(float)
                target_x = (target_end_date - recent.index[0]).days

                if x.std() > 0:
                    slope, intercept = np.polyfit(x, y, 1)
                    trend_component = intercept + slope * target_x
                else:
                    trend_component = float(y[-1])
                trend_component = max(0.0, float(trend_component))

            # (2) Analogue component: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)
            idx_np = series.index.to_numpy()
            at_np = np.datetime64(analogue_target)
            window_mask = np.abs(idx_np - at_np) <= np.timedelta64(14, "D")
            window_values = series[window_mask]

            if len(window_values) >= 1:
                analogue_component = float(window_values.mean())
            else:
                # Fallback: nearest observation to analogue_target
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    analogue_component = float(series.iloc[idx])
                else:
                    analogue_component = None

            # (3) Blend
            if analogue_component is not None:
                prediction = 0.5 * trend_component + 0.5 * analogue_component
            else:
                prediction = trend_component

        else:
            # Long-lag: windowed annual analogue (parent logic)
            analogue_target = target_end_date - pd.Timedelta(days=365)
            idx_np = series.index.to_numpy()
            at_np = np.datetime64(analogue_target)
            window_mask = np.abs(idx_np - at_np) <= np.timedelta64(14, "D")
            window_values = series[window_mask]

            if len(window_values) >= 1:
                prediction = float(window_values.mean())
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
