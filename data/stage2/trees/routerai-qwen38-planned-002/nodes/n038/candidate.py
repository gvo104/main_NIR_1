"""Nearest same-season observation scaled by year-over-year intensity ratio.
Uses the observation closest in day-of-year to the target as a seasonal base,
then scales by the ratio of recent 8-week mean to the same 8-week window
one year earlier. This captures both seasonality and inter-season intensity
changes that the parent's static seasonal-index approach misses."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0

    persistence = float(values[-1])

    if n < 5:
        return max(0.0, persistence)

    # Step 3: target day of year
    target_doy = target_end.dayofyear

    # Step 4: find nearest same-season observation (circular distance mod 365)
    doys = np.array([d.dayofyear for d in dates])
    diffs = np.abs(doys - target_doy).astype(float)
    circ_diffs = np.minimum(diffs, 365.0 - diffs)
    idx_nn = int(np.argmin(circ_diffs))
    min_dist = circ_diffs[idx_nn]
    v_nn = float(values[idx_nn])
    d_nn = dates[idx_nn]

    # Step 5: if no observation within 60 days circular, use persistence
    if min_dist > 60:
        prediction = persistence
        return max(0.0, prediction) if np.isfinite(prediction) else persistence

    # Step 6: intensity ratio
    last_date = dates[-1]
    # recent_window: 56 days ending at last available date
    recent_start = last_date - pd.Timedelta(days=56)
    recent_mask = (dates >= recent_start) & (dates <= last_date)
    recent_values = values[recent_mask]
    recent_mean = (
        float(np.mean(recent_values)) if len(recent_values) > 0 else persistence
    )

    # prior_window: 8 weeks ending at (d_nn - 364 days)
    prior_end = d_nn - pd.Timedelta(days=364)
    prior_start = prior_end - pd.Timedelta(days=56)
    prior_mask = (dates >= prior_start) & (dates <= prior_end)
    prior_values = values[prior_mask]

    if len(prior_values) >= 2:
        prior_mean = float(np.mean(prior_values))
        intensity_ratio = recent_mean / max(prior_mean, 1.0)
    else:
        intensity_ratio = 1.0

    # Step 7: clamp intensity ratio
    intensity_ratio = float(np.clip(intensity_ratio, 0.3, 3.0))

    # Step 8: prediction
    prediction = v_nn * intensity_ratio

    # Step 9: final clamping
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = persistence

    return prediction


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
