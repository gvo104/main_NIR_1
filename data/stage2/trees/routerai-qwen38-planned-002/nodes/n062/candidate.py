"""LightGBM with date-aligned lags and cyclical seasonal features, blended with
the parent's gap-aware persistence-seasonal formula. Trains supervised pairs
(features at week t -> admissions at t+1) using 52/104-week lags, rolling means,
and sin/cos seasonality. Blends model output with the parent, shifting weight
toward the parent as the observation-to-target gap grows to handle distribution
shift from limited recent data."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

NS_PER_DAY = 86400000000000


def _parent_blend(days, vals, target_day):
    last_day = int(days[-1])
    last_val = float(vals[-1])
    gap = target_day - last_day
    anchor_day = target_day - 364
    diffs = np.abs(days - anchor_day)
    idx = int(np.argmin(diffs))
    last_year_val = float(vals[idx])
    if diffs[idx] > 28:
        last_year_val = last_val
    w = min(1.0, gap / 28.0)
    pred = (1.0 - w) * last_val + w * last_year_val
    if len(vals) >= 8:
        slope = float(vals[-4:].mean() - vals[-8:-4].mean())
        if abs(slope) > 0.10 * last_val:
            pred += w * slope * (gap / 7.0) * 0.5
    return max(0.0, pred)


def _build_feat(days, vals, target_day, iso_week):
    n = len(vals)
    a52 = target_day - 364
    d52 = np.abs(days - a52)
    i52 = int(np.argmin(d52))
    lag52 = float(vals[i52]) if d52[i52] <= 28 else 0.0
    m52 = 1.0 if d52[i52] <= 28 else 0.0
    a104 = target_day - 728
    d104 = np.abs(days - a104)
    i104 = int(np.argmin(d104))
    lag104 = float(vals[i104]) if d104[i104] <= 28 else 0.0
    m104 = 1.0 if d104[i104] <= 28 else 0.0
    r4 = float(np.mean(vals[-4:])) if n >= 4 else float(np.mean(vals))
    r8 = float(np.mean(vals[-8:])) if n >= 8 else float(np.mean(vals))
    r13 = float(np.mean(vals[-13:])) if n >= 13 else float(np.mean(vals))
    sw = np.sin(2 * np.pi * iso_week / 52.0)
    cw = np.cos(2 * np.pi * iso_week / 52.0)
    lv = float(vals[-1])
    gap = target_day - int(days[-1])
    return np.array([lag52, lag104, r4, r8, r13, sw, cw, lv, gap, m52, m104])


def forecast(history, task):
    target_day = int(pd.Timestamp(task["target_end_date"]).value) // NS_PER_DAY
    history = history.sort_values("date").reset_index(drop=True)
    days = history["date"].values.astype(np.int64) // NS_PER_DAY
    vals = history["admissions"].values.astype(np.float64)
    n = len(vals)

    p_pred = _parent_blend(days, vals, target_day)
    if n < 30:
        return max(0.0, p_pred)

    iso_weeks = pd.to_datetime(history["date"]).isocalendar().week.values.astype(int)

    X, y = [], []
    for i in range(n - 1):
        tw = int(iso_weeks[i + 1])
        feat = _build_feat(days[: i + 1], vals[: i + 1], int(days[i + 1]), tw)
        X.append(feat)
        y.append(vals[i + 1])
    X = np.array(X)
    y = np.array(y)

    target_ts = pd.Timestamp(task["target_end_date"])
    t_iso = int(target_ts.isocalendar()[1])
    Xp = _build_feat(days, vals, target_day, t_iso)

    model = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_child_samples=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
        n_jobs=1,
    )
    model.fit(X, y)
    lgbm_pred = float(model.predict(Xp.reshape(1, -1))[0])
    if not np.isfinite(lgbm_pred) or lgbm_pred < 0:
        lgbm_pred = 0.0

    gap = target_day - int(days[-1])
    if gap <= 7:
        alpha = 0.7
    elif gap <= 14:
        alpha = 0.5
    elif gap <= 28:
        alpha = 0.3
    else:
        alpha = 0.1

    pred = alpha * lgbm_pred + (1.0 - alpha) * p_pred
    return max(0.0, float(pred))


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
