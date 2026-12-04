"""Forecast weekly US influenza hospital admissions using harmonic regression with trend,
seasonality, momentum, and explicit gap-awareness.

This implementation improves upon the parent by replacing rigid one-hot week dummies with
smooth Fourier basis functions, which better capture shifting seasonal peaks without
overparameterization. It additionally incorporates a lag-1 momentum term and an explicit
'weeks-to-target-from-last-obs' feature to robustly handle large availability gaps between
the historical cutoff and the forecast origin."""

import json
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from pathlib import Path


def solve():
    hist_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    pred_dir = Path("working")
    pred_file = pred_dir / "prediction.json"

    pred_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(hist_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True).dropna(subset=["admissions"])

    with task_path.open(encoding="utf-8") as f:
        task = json.load(f)
    target_date = pd.to_datetime(task["target_end_date"])

    # Continuous time index in weeks relative to the first observation
    t0 = df["date"].iloc[0]
    df["t"] = (df["date"] - t0).dt.days / 7.0

    # Smooth annual seasonality using Fourier terms (period = 52 weeks)
    # Up to 3 harmonics capture main seasonal shapes efficiently for ~100 rows.
    for k in range(1, 4):
        df[f"sin_k{k}"] = np.sin(2 * np.pi * k * df["t"] / 52.0)
        df[f"cos_k{k}"] = np.cos(2 * np.pi * k * df["t"] / 52.0)

    # Short-term momentum: previous week's admissions
    df["lag1"] = df["admissions"].shift(1).fillna(0.0)

    # Gap awareness: distance from the last historical record to the target date
    last_hist_date = df["date"].iloc[-1]
    df["gap_weeks"] = (df["date"] - last_hist_date).dt.days / 7.0

    feature_cols = (
        ["t"]
        + [f"sin_k{k}" for k in range(1, 4)]
        + [f"cos_k{k}" for k in range(1, 4)]
        + ["lag1", "gap_weeks"]
    )

    X_train = df[feature_cols].values.astype(np.float64)
    y_train = df["admissions"].values.astype(np.float64)

    # Fixed regularization ensures full determinism and stability across varying history lengths.
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    # Construct prediction features for the target date
    t_target = (target_date - t0).days / 7.0
    last_admission = df["admissions"].iloc[-1]
    if pd.isna(last_admission):
        last_admission = 0.0

    pred_feat = np.array(
        [
            [
                t_target,
                np.sin(2 * np.pi * 1 * t_target / 52.0),
                np.cos(2 * np.pi * 1 * t_target / 52.0),
                np.sin(2 * np.pi * 2 * t_target / 52.0),
                np.cos(2 * np.pi * 2 * t_target / 52.0),
                np.sin(2 * np.pi * 3 * t_target / 52.0),
                np.cos(2 * np.pi * 3 * t_target / 52.0),
                last_admission,
                (target_date - last_hist_date).days / 7.0,
            ]
        ],
        dtype=np.float64,
    )

    raw_pred = model.predict(pred_feat)[0]
    final_prediction = max(0.0, raw_pred)

    result = {"prediction": round(final_prediction, 2)}
    pred_file.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    solve()
