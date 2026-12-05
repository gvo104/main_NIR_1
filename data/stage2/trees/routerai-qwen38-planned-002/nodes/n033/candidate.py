"""Damped log-linear trend on deseasonalized weekly influenza admissions.
Fixes the parent's inverse-transform bug (exp(y-1) -> exp(y)-1) and replaces
naive slope extrapolation with a standard damped-trend formulation centered
at the last observation. The damped trend uses phi=0.92, so the cumulative
extrapolation over h weeks is slope*(1-phi^h)/(1-phi), preventing over-
extrapolation at origins with large calendar gaps (up to 29 weeks)."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    n = len(values)
    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)

    overall_median = np.median(values)
    if overall_median <= 0:
        return max(0.0, float(values[-1]))

    # Map week 53 to week 1 for 52-week circular indexing
    iso_weeks_mapped = np.where(iso_weeks == 53, 1, iso_weeks)
    target_week_mapped = 1 if target_week == 53 else target_week

    # Raw seasonal index per ISO week (median ratio to overall median)
    raw_idx = np.full(52, np.nan)
    for wk in range(1, 53):
        mask = iso_weeks_mapped == wk
        if mask.sum() > 0:
            raw_idx[wk - 1] = float(np.median(values[mask]) / overall_median)

    # Circular kernel smoothing with renormalization over available neighbors
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    smoothed = np.full(52, np.nan)
    for i in range(52):
        num, den = 0.0, 0.0
        for d in range(-2, 3):
            neighbor = (i + d) % 52
            if not np.isnan(raw_idx[neighbor]):
                w = kernel[d + 2]
                num += w * raw_idx[neighbor]
                den += w
        smoothed[i] = num / den if den > 0 else 1.0

    # Deseasonalize each observation
    smoothed_per_obs = np.array(
        [
            (
                smoothed[wk - 1]
                if not np.isnan(smoothed[wk - 1]) and smoothed[wk - 1] > 0
                else 1.0
            )
            for wk in iso_weeks_mapped
        ]
    )
    deseasonalized = values / smoothed_per_obs

    # Log-transform with +1 offset for safety near zero
    log_des = np.log(deseasonalized + 1.0)

    # Fit linear trend on log-deseasonalized values
    t = np.arange(n, dtype=float)
    if n < 4:
        intercept = float(np.mean(log_des))
        slope = 0.0
    else:
        slope, intercept = np.polyfit(t, log_des, 1)

    # Damped trend extrapolation centered at the last observation
    gap_weeks = max((target_end - dates[-1]).days / 7.0, 0.0)
    phi = 0.92

    log_level_last = intercept + slope * (n - 1)
    if gap_weeks > 0 and slope != 0:
        damped_extrapolation = slope * (1.0 - phi**gap_weeks) / (1.0 - phi)
    else:
        damped_extrapolation = 0.0

    log_level_target = log_level_last + damped_extrapolation

    # Correct inverse: exp(y) - 1 (NOT exp(y - 1))
    deseasonalized_target = np.exp(log_level_target) - 1.0

    # Apply seasonal index for target week
    idx_target = smoothed[target_week_mapped - 1]
    if np.isnan(idx_target) or idx_target <= 0:
        idx_target = 1.0

    prediction = max(0.0, float(deseasonalized_target * idx_target))
    return prediction


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
