"""Fourier harmonic seasonal adjustment with gap-adaptive blending.
Fits a 2-harmonic Fourier curve (5 params) to log(1+admissions) to capture
the dominant influenza seasonality with minimal degrees of freedom. Blends
persistence with the seasonal ratio using a gap-size-dependent weight:
small gaps rely on persistence, large gaps receive full seasonal correction.
Falls back to persistence for short histories or exceptions."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    last_val = float(values[-1])
    last_date = dates[-1]
    gap_weeks = round((target_end - last_date).days / 7)

    # Small gap: pure persistence
    if gap_weeks <= 2:
        return max(0.0, last_val)

    # Short history: persistence fallback
    if len(values) < 30:
        return max(0.0, last_val)

    try:
        # Continuous week index relative to first observation
        first_date = dates[0]
        w = (dates - first_date).days / 7.0

        # Design matrix: intercept + 2 harmonics (4 Fourier terms)
        X = np.column_stack(
            [
                np.ones(len(w)),
                np.cos(2.0 * np.pi * w / 52.0),
                np.sin(2.0 * np.pi * w / 52.0),
                np.cos(4.0 * np.pi * w / 52.0),
                np.sin(4.0 * np.pi * w / 52.0),
            ]
        )

        # OLS fit on log1p scale
        y = np.log1p(values)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

        # Multiplicative seasonal factor (Fourier terms only, no intercept)
        def seasonal_factor(w_val):
            sf = (
                beta[1] * np.cos(2.0 * np.pi * w_val / 52.0)
                + beta[2] * np.sin(2.0 * np.pi * w_val / 52.0)
                + beta[3] * np.cos(4.0 * np.pi * w_val / 52.0)
                + beta[4] * np.sin(4.0 * np.pi * w_val / 52.0)
            )
            return np.exp(sf)

        w_last = (last_date - first_date).days / 7.0
        w_target = (target_end - first_date).days / 7.0

        s_last = seasonal_factor(w_last)
        s_target = seasonal_factor(w_target)

        # Guard against extreme ratios
        r = s_target / s_last
        r = np.clip(r, 0.1, 10.0)

        # Gap-adaptive blend: 0 at gap=0, 1 at gap>=10
        alpha = min(1.0, gap_weeks / 10.0)
        prediction = last_val * (1.0 + alpha * (r - 1.0))

        return max(0.0, float(prediction))
    except Exception:
        return max(0.0, last_val)


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
