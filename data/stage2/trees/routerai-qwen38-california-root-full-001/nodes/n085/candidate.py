"""
Long-lag prior-year-only with severity ratio damp for weekly CA flu admissions.

Mechanism:
- Read task.json and history.csv, sort by date, filter finite.
- If n==0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28: prediction = last_val (pure persistence).
- If lag_days > 28:
  - prior_date = target_end_date - 364d
  - Find closest finite historical row to prior_date within 21d -> py_target
  - Find closest finite historical row to (last_obs_date - 364d) within 21d -> py_last
  - If py_target is available:
    - If py_last is available and py_last > 0:
      - ratio = last_val / py_last
      - damped_ratio = sqrt(ratio)  (geometric mean of ratio and 1)
      - prediction = py_target * 0.5 * (1 + damped_ratio)
    - Else (py_last missing or 0): prediction = py_target
  - If py_target not available: prediction = last_val
- Final safety: clamp to max(0, prediction); if not finite, use median or 0.

Applicability: For long-lag origins (161-203 day gap), the last released observation
is from spring while the target falls in peak flu season (Nov). The prior-year
same-week value is far more seasonally informative. The damped severity ratio
adjusts for year-to-year epidemic intensity by scaling the prior-year target
by the geometric mean of (last_val/py_last) and 1, which anchors the forecast
to the seasonal peak while gently adjusting for relative severity.

Deviation from parent: Replaces the fixed 0.7/0.3 blend with a data-driven
severity-ratio damp. When the current season's spring value is much higher
than the prior year's spring, the forecast is scaled up proportionally (but
damped via geometric mean). When they are similar, the forecast stays close
to the prior-year target. This avoids over-reliance on a seasonally irrelevant
spring value while still reflecting potentially more severe seasons.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter for finite admissions
        df_finite = df[df["admissions"].notna()].copy()
        df_finite = df_finite[np.isfinite(df_finite["admissions"])].reset_index(
            drop=True
        )

        if len(df_finite) == 0:
            prediction = 0.0
        else:
            last_obs_date = df_finite["date"].iloc[-1]
            last_val = float(df_finite["admissions"].iloc[-1])
            lag_days = (target_end_date - last_obs_date.to_pydatetime()).days

            if lag_days <= 28:
                prediction = last_val
            else:
                # Find py_target: closest row to (target_end_date - 364d) within 21d
                prior_date = target_end_date - timedelta(days=364)
                date_diffs = (df_finite["date"] - pd.Timestamp(prior_date)).abs()
                idx = date_diffs.idxmin()
                closest_date = df_finite["date"].iloc[idx]
                distance_days = abs((closest_date.to_pydatetime() - prior_date).days)

                if distance_days <= 21:
                    py_target = float(df_finite["admissions"].iloc[idx])
                else:
                    py_target = None

                # Find py_last: closest row to (last_obs_date - 364d) within 21d
                last_prior_date = last_obs_date.to_pydatetime() - timedelta(days=364)
                date_diffs_last = (
                    df_finite["date"] - pd.Timestamp(last_prior_date)
                ).abs()
                idx_last = date_diffs_last.idxmin()
                closest_date_last = df_finite["date"].iloc[idx_last]
                distance_days_last = abs(
                    (closest_date_last.to_pydatetime() - last_prior_date).days
                )

                if distance_days_last <= 21:
                    py_last = float(df_finite["admissions"].iloc[idx_last])
                else:
                    py_last = None

                if py_target is not None:
                    if py_last is not None and py_last > 0:
                        ratio = last_val / py_last
                        damped_ratio = np.sqrt(ratio)
                        prediction = py_target * 0.5 * (1.0 + damped_ratio)
                    else:
                        prediction = py_target
                else:
                    prediction = last_val

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0:
            finite_vals = df["admissions"].dropna()
            finite_vals = finite_vals[np.isfinite(finite_vals)]
            if len(finite_vals) > 0:
                prediction = float(finite_vals.median())
            else:
                prediction = 0.0
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
