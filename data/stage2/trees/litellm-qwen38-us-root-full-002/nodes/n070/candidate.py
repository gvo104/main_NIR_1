"""
Damped Holt-Winters seasonal forecast for short lags, multi-season base for long lags.

Mechanism:
1. Read task.json and history.csv, sort by date, use only published rows.
2. Compute lag_days = (target_end_date - last_date).days and h = max(1, round(lag_days/7)).
3. If lag_days <= 28 and len(df) >= 104:
   - Use last up to 104 rows as training data.
   - Determine seasonality type: multiplicative if all values > 0, else additive.
   - Grid search alpha in {0.3,0.6,0.8}, beta in {0.02,0.05,0.1}, gamma in {0.05,0.15,0.3}
     by minimum one-step-ahead MAE over the last 26 fit rows after warm-up (first 52 rows).
     Ties broken by smallest parameter values (natural iteration order).
   - Fit damped Holt-Winters (period 52, damping 0.9) with best parameters.
   - Forecast h steps ahead, take the h-th value.
4. If lag_days > 28, len(df) < 104, or fit fails/is nonfinite:
   - Multi-season base: for k=1,2,3, find value at target_end_date - 364*k (±7 days).
   - If no candidates found: median of last 52 rows (or 0 if no data).
   - If one candidate: use it.
   - If multiple: normalized recency-weighted average with weights 0.75^(k-1).
5. Clamp to finite nonnegative.

Applicability: The damped seasonal EWES captures current-season acceleration
in the last several weeks that a single YoY ratio discards. The multi-season
base for long lags avoids relying on a single year's analogue.

Deviation: None from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def holt_winters_fit(y, m, phi, alpha, beta, gamma, multiplicative):
    """Fit damped Holt-Winters; return one-step-ahead forecasts and final state."""
    T = len(y)

    l = np.zeros(T)
    b = np.zeros(T)
    s = np.zeros(m)

    # Initialize: level = mean of first m, trend = 0, seasonal = 0 (add) or 1 (mul)
    l[0] = np.mean(y[:m])
    b[0] = 0.0
    if multiplicative:
        s[:] = 1.0
    else:
        s[:] = 0.0

    forecasts = np.full(T, np.nan)

    for t in range(1, T):
        season = t % m

        # One-step-ahead forecast for time t (made at time t-1)
        if multiplicative:
            forecasts[t] = (l[t - 1] + phi * b[t - 1]) * s[season]
        else:
            forecasts[t] = l[t - 1] + phi * b[t - 1] + s[season]

        # Update level
        if multiplicative:
            s_val = s[season]
            if s_val > 0:
                l[t] = alpha * (y[t] / s_val) + (1 - alpha) * (
                    l[t - 1] + phi * b[t - 1]
                )
            else:
                l[t] = (1 - alpha) * (l[t - 1] + phi * b[t - 1])
        else:
            l[t] = alpha * (y[t] - s[season]) + (1 - alpha) * (
                l[t - 1] + phi * b[t - 1]
            )

        # Update trend
        b[t] = beta * (l[t] - l[t - 1]) + (1 - beta) * phi * b[t - 1]

        # Update seasonal
        if multiplicative:
            if l[t] > 0:
                s[season] = gamma * (y[t] / l[t]) + (1 - gamma) * s[season]
        else:
            s[season] = gamma * (y[t] - l[t]) + (1 - gamma) * s[season]

    return forecasts, l, b, s


def holt_winters_forecast(l, b, s, h, m, phi, multiplicative):
    """Make h-step-ahead forecast from final state."""
    if phi == 1.0:
        damped_sum = phi * h
    else:
        damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)

    T = len(l)
    season = (T + h - 1) % m

    if multiplicative:
        return (l[-1] + damped_sum * b[-1]) * s[season]
    else:
        return l[-1] + damped_sum * b[-1] + s[season]


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    if len(df) == 0:
        return None

    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        val = float(exact.iloc[0]["admissions"])
        if np.isfinite(val):
            return val
        return None

    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        val = float(df.loc[closest_idx, "admissions"])
        if np.isfinite(val):
            return val
    return None


def multi_season_base(df, target_end_date):
    """Multi-season base: find values at target_end_date - 364*k for k=1,2,3."""
    candidates = []

    for k in range(1, 4):
        target = target_end_date - pd.Timedelta(days=364 * k)
        val = find_value_near_date(df, target, tolerance_days=7)
        if val is not None and np.isfinite(val):
            candidates.append((k, val))

    if len(candidates) == 0:
        last52 = df.tail(52)
        if len(last52) > 0:
            val = float(last52["admissions"].median())
            if np.isfinite(val):
                return val
        return 0.0

    if len(candidates) == 1:
        return candidates[0][1]

    # Multiple candidates: normalized recency weights 0.75^(k-1)
    weights = np.array([0.75 ** (k - 1) for k, _ in candidates])
    values = np.array([v for _, v in candidates])
    return float(np.average(values, weights=weights))


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_date).days
    h = max(1, round(lag_days / 7))

    prediction = None

    if lag_days <= 28 and len(df) >= 104:
        # Short-lag branch: damped Holt-Winters
        train_len = min(104, len(df))
        y = df["admissions"].iloc[-train_len:].values.astype(float)
        m = 52
        phi = 0.9

        # Determine seasonality type
        multiplicative = bool(np.all(y > 0))

        # Grid search
        alphas = [0.3, 0.6, 0.8]
        betas = [0.02, 0.05, 0.1]
        gammas = [0.05, 0.15, 0.3]

        best_mae = np.inf
        best_params = None

        for alpha in alphas:
            for beta in betas:
                for gamma in gammas:
                    try:
                        forecasts, l, b, s = holt_winters_fit(
                            y, m, phi, alpha, beta, gamma, multiplicative
                        )
                        T = len(y)
                        eval_start = max(m, T - 26)
                        eval_end = T
                        if eval_end > eval_start:
                            mae = np.mean(
                                np.abs(
                                    y[eval_start:eval_end]
                                    - forecasts[eval_start:eval_end]
                                )
                            )
                            if np.isfinite(mae) and mae < best_mae:
                                best_mae = mae
                                best_params = (alpha, beta, gamma)
                    except Exception:
                        continue

        if best_params is not None:
            alpha, beta, gamma = best_params
            try:
                forecasts, l, b, s = holt_winters_fit(
                    y, m, phi, alpha, beta, gamma, multiplicative
                )
                pred = holt_winters_forecast(l, b, s, h, m, phi, multiplicative)
                if np.isfinite(pred) and pred >= 0:
                    prediction = float(pred)
            except Exception:
                prediction = None

    # Fallback: multi-season base
    if prediction is None:
        prediction = multi_season_base(df, target_end_date)

    # Clamp to finite nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or np.isnan(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
