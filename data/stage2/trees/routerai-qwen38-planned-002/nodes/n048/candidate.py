"""Gap-adaptive blend of persistence and recency-weighted seasonal forecast using numpy datetime64 integer arithmetic.
Replaces pandas TimedeltaIndex subtraction with raw int64 nanosecond differences to avoid pandas version-specific
accessor issues. When the last observation is close to the target, persistence dominates; when the gap is large
(different season), the recency-weighted seasonal level takes over.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_ns = target_end.to_datetime64().astype("int64")
    target_iso_week = int(target_end.isocalendar().week)

    # Persistence: last observed value
    persistence = float(history["admissions"].iloc[-1])

    # Convert dates to numpy datetime64[ns] int64
    dates_ns = history["date"].values.astype("datetime64[ns]").astype("int64")
    admissions = history["admissions"].values.astype(float)

    # ISO week for all history rows
    hist_iso_week = history["date"].dt.isocalendar()["week"].astype(int).values

    # Find same-week observations
    same_week_indices = np.where(hist_iso_week == target_iso_week)[0]

    if len(same_week_indices) > 0:
        # Recency-weighted average with 52-week half-life using numpy int64 arithmetic
        dist_ns = np.abs(dates_ns[same_week_indices] - target_ns)
        dist_days = dist_ns / 86400e9
        dist_weeks = dist_days / 7.0
        weights = np.power(0.5, dist_weeks / 52.0)
        seasonal_forecast = float(
            np.sum(weights * admissions[same_week_indices]) / np.sum(weights)
        )
    else:
        # Fallback: closest ISO week by circular distance
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(np.argmin(circular))
        seasonal_forecast = float(admissions[closest_idx])

    # Gap in weeks between last observation and target using numpy int64 arithmetic
    gap_weeks = max(0.0, (target_ns - dates_ns[-1]) / 86400e9 / 7.0)

    # Persistence weight: high when gap small, low when gap large
    w = 1.0 / (1.0 + gap_weeks / 8.0)

    # Additive blend
    forecast_val = w * persistence + (1.0 - w) * seasonal_forecast

    return max(0.0, float(forecast_val))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
