"""Fixed manual Ridge reference for the FluSight rolling-origin task."""

from datetime import date, timedelta
from math import cos, pi, sin
from statistics import mean

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ForecastFold


def _features(history: dict[date, int], target: date) -> list[float] | None:
    lag_dates = [target - timedelta(weeks=lag) for lag in (2, 3, 4, 5)]
    if not all(day in history for day in lag_dates):
        return None

    recent = [history[day] for day in lag_dates]
    last, previous, _, oldest = recent
    seasonal = history.get(target - timedelta(weeks=52))
    phase = 2 * pi * (target.timetuple().tm_yday - 1) / 365.25
    return [
        last,
        mean(recent),
        last - previous,
        (last - oldest) / 3,
        sin(phase),
        cos(phase),
        last if seasonal is None else seasonal,
        float(seasonal is not None),
    ]


def forecast_manual_ridge(fold: ForecastFold) -> float:
    history = dict(fold.history)
    target = fold.target_end_date
    last = fold.history[-1][1]
    seasonal = history.get(target - timedelta(weeks=52), last)
    fallback = (last + seasonal) / 2

    features = _features(history, target)
    if features is None:
        return fallback
    samples = [
        (row, value)
        for day, value in fold.history
        if (row := _features(history, day)) is not None
    ]
    if not samples:
        return fallback

    features_train, targets = zip(*samples, strict=True)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(features_train, targets)
    return max(0.0, float(model.predict([features])[0]))
