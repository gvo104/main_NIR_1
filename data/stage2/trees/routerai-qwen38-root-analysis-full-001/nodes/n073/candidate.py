"""
Horizon-matched LightGBM long-lag blend for weekly US influenza hospital admissions.

Mechanism:
- For long-lag origins (h > 4 weeks, i.e., last observation is more than 28 days before
  target): Trains a regularized LightGBM regressor on historical targets that share the
  same lag_days (horizon-matched). Features include recent levels (y1, y2, y3),
  year-over-year ratios (ratio1, ratio3), the seasonal reference S, horizon in weeks,
  and calendar features (month, ISO week). The final prediction is a blend:
  0.8 * S_target + 0.2 * model_pred.

- For short-lag origins (h <= 4 weeks): Uses the parent's YoY ratio trend extrapolation
  (OLS on up to 6 recent YoY ratios vs weeks before target, projected to t=0).

- Fallback hierarchy when S_target is unavailable: same-month mean, then overall mean.

Applicability:
- Long-lag branch activates when the last observation lags the target by more than 28 days.
  The model leverages current-season level information and YoY contrast to adjust the
  seasonal naive forecast, reducing bias when current-season signals persist.
- Short-lag branch captures the momentum of the YoY ratio during the autumn rise phase.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def nearest(df, target_date, window_days=14, cutoff=None):
    """
    Find the value in df closest to target_date within window_days.
    If cutoff is provided, only consider rows with date <= cutoff.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    if cutoff is not None:
        mask = mask & (df["date"] <= cutoff)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def build_features(df, Ld, Td, cutoff):
    """
    Build feature vector for a given (last_obs_date, target_date, cutoff) triple.
    All lookups respect the cutoff to avoid using future information.
    """
    y1 = nearest(df, Ld, 7, cutoff)
    if y1 is None:
        y1 = 0.0
    y2 = nearest(df, Ld - pd.Timedelta(days=7), 7, cutoff)
    if y2 is None:
        y2 = 0.0
    y3 = nearest(df, Ld - pd.Timedelta(days=14), 7, cutoff)
    if y3 is None:
        y3 = 0.0

    r1 = nearest(df, Ld - pd.Timedelta(days=364), 14, cutoff)
    if r1 is None:
        r1 = 0.0
    ratio1 = y1 / r1 if r1 > 0 else 0.0

    r3 = nearest(df, Ld - pd.Timedelta(days=378), 14, cutoff)
    if r3 is None:
        r3 = 0.0
    ratio3 = y3 / r3 if r3 > 0 else 0.0

    S = nearest(df, Td - pd.Timedelta(days=364), 14, cutoff)
    if S is None:
        S = nearest(df, Td - pd.Timedelta(days=364), 28, cutoff)
    if S is None:
        S = 0.0

    h_weeks = (Td - Ld).days / 7.0
    month = Td.month
    week = int(Td.isocalendar().week)

    return [y1, y2, y3, ratio1, ratio3, S, h_weeks, month, week]


def _short_lag_yoy_trend(df, target_end_date, S_target):
    """Parent's short-lag YoY ratio trend extrapolation."""
    n_obs = min(6, len(df))
    pairs = []

    for i in range(1, n_obs + 1):
        obs_date = df["date"].iloc[-i]
        obs_value = float(df["admissions"].iloc[-i])

        ref_date = obs_date - pd.Timedelta(days=364)
        ref_value = nearest(df, ref_date, 14)

        if ref_value is not None and ref_value > 0:
            ratio = obs_value / ref_value
            t = (target_end_date - obs_date).days / 7.0
            pairs.append((t, ratio))

    if len(pairs) >= 3:
        t_arr = np.array([p[0] for p in pairs], dtype=np.float64)
        r_arr = np.array([p[1] for p in pairs], dtype=np.float64)
        coeffs = np.polyfit(t_arr, r_arr, 1)
        b, a = coeffs
        ratio_target = a + b * 0.0
        ratio_target = float(np.clip(ratio_target, 0.3, 3.0))
        return S_target * ratio_target
    elif len(pairs) >= 1:
        ratio_target = float(np.clip(pairs[0][1], 0.3, 3.0))
        return S_target * ratio_target
    else:
        return S_target


def _fallback_mean(df, target_end_date):
    """Same-month mean then overall mean fallback."""
    target_month = target_end_date.month
    months_in_range = {
        ((target_month - 2) % 12) + 1,
        target_month,
        (target_month % 12) + 1,
    }
    month_mask = df["date"].dt.month.isin(months_in_range)
    subset = df[month_mask]
    if len(subset) > 0:
        return float(subset["admissions"].mean())
    else:
        return float(df["admissions"].mean())


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days
        h = lag_days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = nearest(df, seasonal_target_date, 14)
        if S_target is None:
            S_target = nearest(df, seasonal_target_date, 28)

        if h > 4 and len(df) >= 10:
            # Long-lag: build horizon-matched training set
            X = []
            y = []
            dates_arr = df["date"].values
            admissions_arr = df["admissions"].values

            for i in range(len(df)):
                Td = df["date"].iloc[i]
                if Td > last_obs_date:
                    continue

                Lc = Td - pd.Timedelta(days=lag_days)
                # Find latest df.date <= Lc
                mask_lc = df["date"] <= Lc
                valid_indices = df.index[mask_lc]
                if len(valid_indices) == 0:
                    continue
                Ld = df["date"].iloc[valid_indices[-1]]

                if Ld >= Td:
                    continue
                if (Lc - Ld).days > 7:
                    continue

                # Check S availability for this target
                Sd = nearest(df, Td - pd.Timedelta(days=364), 14, cutoff=Ld)
                if Sd is None:
                    Sd = nearest(df, Td - pd.Timedelta(days=364), 28, cutoff=Ld)
                if Sd is None or Sd <= 0:
                    continue

                feats = build_features(df, Ld, Td, Ld)
                X.append(feats)
                y.append(float(df["admissions"].iloc[i]))

            if len(X) >= 10:
                X_arr = np.array(X, dtype=np.float64)
                y_arr = np.array(y, dtype=np.float64)

                model = LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=2,
                    num_leaves=4,
                    min_child_samples=10,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=0,
                    n_jobs=1,
                    verbose=-1,
                )
                model.fit(X_arr, y_arr)

                # Predict for current origin
                pred_features = build_features(
                    df, last_obs_date, target_end_date, last_obs_date
                )
                pred_features_arr = np.array([pred_features], dtype=np.float64)
                model_pred = float(model.predict(pred_features_arr)[0])

                if not np.isfinite(model_pred):
                    model_pred = 0.0
                model_pred = float(np.clip(model_pred, 0, 10000))

                if S_target is not None and S_target > 0:
                    prediction = 0.8 * S_target + 0.2 * model_pred
                else:
                    prediction = model_pred
            else:
                # Not enough training samples, fall back to S_target
                if S_target is not None and S_target > 0:
                    prediction = S_target
                else:
                    prediction = _fallback_mean(df, target_end_date)
        else:
            # Short-lag or insufficient data for model
            if S_target is not None and S_target > 0:
                if h <= 4:
                    prediction = _short_lag_yoy_trend(df, target_end_date, S_target)
                else:
                    prediction = S_target
            else:
                prediction = _fallback_mean(df, target_end_date)

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
