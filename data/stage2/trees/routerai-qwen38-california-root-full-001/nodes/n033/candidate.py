"""
Horizon-matched LightGBM lag-calendar model for weekly CA influenza hospital admissions.

Mechanism:
- Determines the forecast lag (days between last observation and target_end_date).
- Selects a horizon set H: H_short=[14] for lag<=28, H_long=[140,147,...,210] for lag>28.
- Builds training samples by iterating over historical target dates t and horizons h in H.
  For each (t, h), the cutoff is t-h (simulated issue date). Only rows <= cutoff are used.
  Features encode the available information at forecast time: lag_days, recent rolling
  statistics (last1, last2, median3, median8, median12), calendar features
  (day_of_year, week, year), and prior-year values (prior1, prior2).
- Fits a LightGBM (or GradientBoosting) regressor to predict admissions at t.
- For the actual forecast, computes the same features with cutoff=last_date and h=actual_lag.
- Fallback: median of last 3 observations if model fails or insufficient training data.

Applicability: Best when the relationship between recent levels, seasonal position, and
prior-year values is nonlinear and depends on the forecast horizon. The explicit lag_days
feature allows the model to learn different behavior for short vs long horizons. The
prior-year features capture seasonal recurrence, while rolling statistics capture recent
trend. This should improve calibration across both 28 short-lag and 7 long-lag origins
compared to a single ratio approach.

Deviation from planner: None significant. The implementation follows the planner direction
faithfully. The "add all H" fallback ensures sufficient training samples when the chosen
horizon bucket alone is insufficient.
"""

import json
import os
import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor

    HAS_LGBM = False


def find_nearest_in_df(df_subset, target_date, max_days=14):
    """Find the observation in df_subset closest to target_date within max_days.
    Returns the admissions value or None."""
    if df_subset.empty:
        return None
    date_diffs = (df_subset["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = date_diffs.idxmin()
        return float(df_subset.loc[idx, "admissions"])
    return None


def build_features(df, target_date, h, cutoff):
    """Build feature vector for target_date with horizon h, using only rows <= cutoff."""
    available = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(available) < 1:
        return None

    # Rolling statistics from available rows
    last1 = float(available["admissions"].iloc[-1])
    last2 = float(available["admissions"].iloc[-2]) if len(available) >= 2 else last1
    median3 = (
        float(available["admissions"].iloc[-3:].median())
        if len(available) >= 3
        else float(available["admissions"].median())
    )
    median8 = (
        float(available["admissions"].iloc[-8:].median())
        if len(available) >= 8
        else float(available["admissions"].median())
    )
    median12 = (
        float(available["admissions"].iloc[-12:].median())
        if len(available) >= 12
        else float(available["admissions"].median())
    )

    # Calendar features
    day_of_year = target_date.dayofyear
    week = target_date.isocalendar()[1]
    year = target_date.year

    # Prior year values (nearest within 14 days, among rows <= cutoff)
    prior1_target = target_date - pd.Timedelta(days=364)
    prior1 = find_nearest_in_df(available, prior1_target, max_days=14)
    if prior1 is None:
        prior1 = 0.0

    prior2_target = target_date - pd.Timedelta(days=728)
    prior2 = find_nearest_in_df(available, prior2_target, max_days=14)
    if prior2 is None:
        prior2 = 0.0

    return {
        "lag_days": float(h),
        "last1": last1,
        "last2": last2,
        "median3": median3,
        "median8": median8,
        "median12": median12,
        "day_of_year": float(day_of_year),
        "week": float(week),
        "year": float(year),
        "prior1": prior1,
        "prior2": prior2,
    }


def build_samples(df, H):
    """Build training samples for the given set of horizons H."""
    X_samples = []
    y_samples = []
    n = len(df)

    for idx in range(n):
        t = df["date"].iloc[idx]
        y = float(df["admissions"].iloc[idx])

        for h in H:
            cutoff = t - pd.Timedelta(days=h)
            n_available = int((df["date"] <= cutoff).sum())
            if n_available < 14:
                continue

            features = build_features(df, t, h, cutoff)
            if features is not None:
                X_samples.append(features)
                y_samples.append(y)

    return X_samples, y_samples


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        # Choose horizon set based on lag bucket
        H_short = [14]
        H_long = list(range(140, 211, 7))

        if lag_days <= 28:
            H = H_short
        else:
            H = H_long

        # Build training samples with chosen H
        X_samples, y_samples = build_samples(df, H)

        # If fewer than 30 samples, add all H values
        if len(X_samples) < 30:
            all_H = H_short + H_long
            X_samples, y_samples = build_samples(df, all_H)

        # If still < 10 samples, skip model and use fallback
        if len(X_samples) < 10:
            if n >= 3:
                prediction = float(df["admissions"].iloc[-3:].median())
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Build feature matrix
            feature_names = [
                "lag_days",
                "last1",
                "last2",
                "median3",
                "median8",
                "median12",
                "day_of_year",
                "week",
                "year",
                "prior1",
                "prior2",
            ]
            X = pd.DataFrame(X_samples)[feature_names]
            y = np.array(y_samples)

            # Fit model
            if HAS_LGBM:
                model = LGBMRegressor(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=3,
                    num_leaves=7,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=0,
                    n_jobs=1,
                    deterministic=True,
                )
            else:
                model = GradientBoostingRegressor(
                    n_estimators=200, learning_rate=0.05, max_depth=3, random_state=0
                )

            model.fit(X, y)

            # Build prediction features for the actual target
            pred_features = build_features(df, target_end_date, lag_days, last_date)

            if pred_features is not None:
                X_pred = pd.DataFrame([pred_features])[feature_names]
                pred = float(model.predict(X_pred)[0])
                if np.isfinite(pred):
                    prediction = max(0.0, pred)
                else:
                    if n >= 3:
                        prediction = float(df["admissions"].iloc[-3:].median())
                    else:
                        prediction = float(df["admissions"].iloc[-1])
            else:
                # Fallback
                if n >= 3:
                    prediction = float(df["admissions"].iloc[-3:].median())
                else:
                    prediction = float(df["admissions"].iloc[-1])

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
