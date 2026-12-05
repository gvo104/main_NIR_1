"""Empirical year-over-year ratio blended with ETS multiplicative seasonal model.
For small gaps (<=2 weeks), uses ETS directly. For larger gaps, blends ETS with
a ratio-based seasonal adjustment derived from prior-year observations. The ratio
measures the seasonal level change between last-observed and target dates using
actual data from 52 weeks prior. Median of nearby observations (±21 days) provides
robustness against single-week noise. Falls back to persistence on short history
or missing prior-year data. This hybrid captures the strength of ETS for short
horizons and the data-driven seasonal shift of the ratio for long gaps."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    last_val = float(values[-1])
    last_date = dates[-1]
    gap_weeks = (target_end - last_date).days / 7.0

    # --- ETS forecast ---
    ets_pred = max(0.0, last_val)
    if len(values) >= 60:
        try:
            offset = 1.0 if np.min(values) <= 0 else 0.0
            vals = values + offset
            model = ExponentialSmoothing(
                vals,
                trend="none",
                seasonal="multiplicative",
                seasonal_periods=52,
                initialization_level="cf",
                initialization_seasonal="heuristic",
                error="additive",
                damped_seasonal=False,
            ).fit(disp=False, maxiter=500)
            n_ahead = max(1, int(np.ceil(gap_weeks)))
            fc = model.forecast(n_ahead)
            ets_pred = max(0.0, float(np.asarray(fc).flatten()[-1]) - offset)
        except Exception:
            ets_pred = max(0.0, last_val)

    # --- Ratio forecast ---
    ratio_pred = max(0.0, last_val)
    if len(values) >= 40:
        target_ly = target_end - pd.Timedelta(days=364)
        last_ly = last_date - pd.Timedelta(days=364)

        mask_t = np.abs((dates - target_ly).days) <= 21
        mask_l = np.abs((dates - last_ly).days) <= 21

        if mask_t.any() and mask_l.any():
            y_t = float(np.median(values[mask_t]))
            y_l = float(np.median(values[mask_l]))
            if y_l >= 30:
                ratio = y_t / y_l
                ratio = float(np.clip(ratio, 0.2, 5.0))
                alpha = min(1.0, max(0.0, (gap_weeks - 1.0) / 5.0))
                ratio_pred = max(0.0, last_val * (1.0 + alpha * (ratio - 1.0)))

    # --- Blend based on gap size ---
    if gap_weeks <= 2:
        pred = ets_pred
    elif gap_weeks <= 12:
        w = (gap_weeks - 2) / 10.0
        pred = (1.0 - w) * ets_pred + w * ratio_pred
    else:
        pred = ratio_pred

    return max(0.0, float(pred))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
