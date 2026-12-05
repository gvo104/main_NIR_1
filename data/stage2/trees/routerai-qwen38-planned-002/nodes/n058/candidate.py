"""LightGBM with calendar, lag, and trend features trained on rolling forecast origins.
Each historical week (index >= 52) serves as a pseudo-origin predicting the next week.
Features encode seasonal position (ISO week sin/cos), year-over-year value with gap,
recent lags, slope, and range. The model learns nonlinear interactions between the
seasonal anchor and local context. Final prediction blends LightGBM with the parent
seasonal-anchor forecast, reducing LightGBM weight for large prediction gaps where
the model's training distribution (gap=7) is least representative."""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor


def parent_forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)
    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_end - last_obs_date).days
    anchor_date = target_end - pd.Timedelta(weeks=52)
    diffs = (history["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = float(diffs.loc[idx].days)
    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val
    w = min(1.0, gap_days / 28.0)
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast
    twelve_weeks_ago = last_obs_date - pd.Timedelta(weeks=12)
    recent_count = int((history["date"] >= twelve_weeks_ago).sum())
    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())
        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj
    return max(0.0, forecast_val)


def compute_features(dates, values, origin_idx, target_date, gap_days):
    feats = {}
    iso_week = target_date.isocalendar()[1]
    feats["iso_week"] = iso_week
    feats["iso_week_sin"] = np.sin(2 * np.pi * iso_week / 52)
    feats["iso_week_cos"] = np.cos(2 * np.pi * iso_week / 52)
    feats["month"] = target_date.month
    anchor = target_date - pd.Timedelta(weeks=52)
    sub = pd.Series(dates[: origin_idx + 1])
    diff_days = (sub - anchor).abs().dt.days.values
    best_idx = int(np.argmin(diff_days))
    best_diff = float(diff_days[best_idx])
    feats["yoy_value"] = float(values[best_idx]) if best_diff <= 28 else 0.0
    feats["yoy_gap_days"] = best_diff
    v = values[: origin_idx + 1]
    feats["lag1"] = float(v[-1])
    feats["lag4_mean"] = float(np.mean(v[-4:])) if len(v) >= 4 else float(v[-1])
    feats["slope4"] = float(np.mean(v[-4:]) - np.mean(v[-8:-4])) if len(v) >= 8 else 0.0
    feats["max12"] = float(np.max(v[-12:])) if len(v) >= 12 else float(np.max(v))
    feats["min12"] = float(np.min(v[-12:])) if len(v) >= 12 else float(np.min(v))
    feats["gap_to_next"] = gap_days
    return feats


def lgbm_forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)
    dates = history["date"].values
    values = history["admissions"].values.astype(float)
    n = len(history)
    if n < 55:
        return None
    X_rows, y_rows = [], []
    for i in range(52, n - 1):
        t_date = pd.Timestamp(dates[i + 1])
        feats = compute_features(dates, values, i, t_date, 7)
        X_rows.append(feats)
        y_rows.append(values[i + 1])
    if len(X_rows) < 15:
        return None
    X = pd.DataFrame(X_rows)
    y = np.array(y_rows)
    model = LGBMRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=4,
        min_child_samples=5,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=5.0,
        reg_lambda=5.0,
        random_state=42,
        verbose=-1,
    )
    model.fit(X, y)
    last_idx = n - 1
    last_obs_date = pd.Timestamp(dates[last_idx])
    gap_days = (target_end - last_obs_date).days
    pred_feats = compute_features(dates, values, last_idx, target_end, gap_days)
    pred_df = pd.DataFrame([pred_feats])
    pred = float(model.predict(pred_df)[0])
    if not np.isfinite(pred) or pred < 0:
        return None
    return pred


def forecast(history, task):
    parent_pred = parent_forecast(history, task)
    lgbm_pred = lgbm_forecast(history, task)
    if lgbm_pred is not None:
        target_end = pd.Timestamp(task["target_end_date"])
        last_obs_date = history.sort_values("date")["date"].iloc[-1]
        gap_days = (target_end - last_obs_date).days
        if gap_days <= 28:
            w_lgbm = 0.6
        elif gap_days <= 56:
            w_lgbm = 0.4
        else:
            w_lgbm = 0.2
        pred = w_lgbm * lgbm_pred + (1.0 - w_lgbm) * parent_pred
    else:
        pred = parent_pred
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
