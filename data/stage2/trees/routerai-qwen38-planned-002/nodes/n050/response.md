

```python
"""Epidemic-intensity ratio projected onto seasonal curve with persistence blend.
Computes current epidemic intensity as recent_level / seasonal_at_last, projects it
onto the target week's seasonal expectation, and blends with persistence using a
gap-dependent weight. This directly maps the epidemic trajectory onto the seasonal
shape rather than applying a small correction to a single point, improving over the
parent's trend-extrapolation + mild seasonal nudge approach."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def _seasonal_at_week(week, hist_iso_week, admissions):
    """Median admissions for the given ISO week, with circular nearest-week fallback."""
    mask = hist_iso_week == week
    if mask.sum() > 0:
        return float(np.median(admissions[mask]))
    # Fallback: nearest weeks circularly (within 3 weeks)
    diffs = np.abs(hist_iso_week - week).astype(float)
    circular = np.minimum(diffs, 52.0 - diffs)
    near_mask = circular <= 3
    if near_mask.sum() > 0:
        return float(np.median(admissions[near_mask]))
    return float(np.median(admissions))


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_week = int(target_end.isocalendar().week)

    last_obs = float(history["admissions"].iloc[-1])
    last_date = history["date"].iloc[-1]

    gap_weeks = max(0.0, (target_end - last_date).days / 7.0)

    # ISO year/week arrays
    iso = history["date"].dt.isocalendar()
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    # Recent level: mean of last min(6, len) observations
    n_recent = min(6, len(history))
    recent_level = float(np.mean(admissions[-n_recent:]))

    # Seasonal expectation at last observation's week
    last_iso_week = int(last_date.isocalendar().week)
    seasonal_at_last = _seasonal_at_week(last_iso_week, hist_iso_week, admissions)

    # Epidemic intensity ratio
    if seasonal_at_last > 1.0:
        intensity = recent_level / seasonal_at_last
    else:
        intensity = 1.0

    # Clip intensity to avoid extreme extrapolation
    intensity = float(np.clip(intensity, 0.05, 15.0))

    # Seasonal expectation at target week
    seasonal_at_target = _seasonal_at_week(target_iso_week, hist_iso_week, admissions)

    # Project intensity onto target seasonal level
    seasonal_forecast = intensity * seasonal_at_target

    # Blend with persistence: trust seasonal more when gap is small
    weight = 1.0 / (1.0 + gap_weeks / 6.0)

    # Boost seasonal trust for very short gaps
    if gap_weeks < 2.0:
        weight = min(1.0, weight * 1.5)

    forecast_val = weight * seasonal_forecast + (1.0 - weight) * last_obs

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
```