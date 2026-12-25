#!/usr/bin/env python3
"""
ETS state-space model with 52-week seasonality for weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Fit statsmodels ExponentialSmoothing with
  additive trend and additive seasonality (period=52) on the full history.
  Forecast h_weeks ahead where h_weeks = gap_days / 7.
- Long-lag (gap > 28 days): If h_weeks <= 20, attempt ETS forecast.
  If h_weeks > 20, skip ETS and use annual analog (closest observation
  to target_end_date - 364 days within 14 days).
- Fallback (ETS failure or skipped): Use parent's 0.6*seasonal_ratio +
  0.4*local_trend for short-lag, or annual analog for long-lag.

Deviation from planner: None material. The planner's logic is implemented
as specified. The data is resampled to a regular 7-day grid to handle any
occasional missing weeks before fitting ETS (which assumes regular spacing).

Control check (sample_id n062):
- 111 rows, last date 2024-11-09, target 2024-11-23, gap=14 days, h_weeks=2
- ETS fitted on ~111 weeks with 52-week seasonality
- The seasonal component at the late-November position should be elevated
  (reflecting the 2023-11-25 value of 459)
- Recent trend is upward (30, 30, 70, 130, 89, 142)
- Expected: forecast > 150 in either ETS or fallback branch
- Fallback: 0.6*142*(459/231) + 0.4*177 ≈ 0.6*282.1 + 0.4*177 ≈ 240.1
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=21):
    """Find the admissions value in df closest to target_date within max_days.

    Returns None if no row is within max_days of target_date.
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df.loc[min_diff_idx, "admissions"])
    return None


def fit_ets_forecast(df, h_weeks):
    """Fit ETS model on full history and return h_weeks-ahead forecast.

    Returns None on any failure (import error, convergence, non-finite, etc.).
    """
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
    except ImportError:
        return None

    values = df["admissions"].values.astype(float)
    dates = pd.DatetimeIndex(df["date"].values)

    # Resample to regular 7-day grid to handle any missing weeks
    first_date = dates[0]
    last_date = dates[-1]
    regular_index = pd.date_range(start=first_date, end=last_date, freq="7D")

    series = pd.Series(values, index=dates)
    series = series.reindex(regular_index)
    series = series.interpolate(method="linear")
    series = series.fillna(0.0)

    if len(series) < 2:
        return None

    try:
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=52,
            initialization_method="estimated",
        )
        fitted = model.fit()
        steps = int(round(h_weeks))
        if steps < 1:
            steps = 1
        fc = fitted.forecast(steps)
        val = float(fc.iloc[-1])
        if not np.isfinite(val):
            return None
        return max(0.0, val)
    except Exception:
        return None


def parent_fallback(df, target_end_date, gap_days, last_admissions, last_date):
    """Parent's exact logic as fallback."""
    if gap_days <= 28:
        h_weeks = max(0.0, (target_end_date - last_date).days / 7.0)
        n_recent = min(4, len(df))
        recent = df.iloc[-n_recent:]

        if len(recent) >= 2:
            x = ((recent["date"] - last_date).dt.days / 7.0).values.astype(float)
            y = recent["admissions"].values.astype(float)
            x_mean = x.mean()
            y_mean = y.mean()
            ss_xy = np.sum((x - x_mean) * (y - y_mean))
            ss_xx = np.sum((x - x_mean) ** 2)
            if ss_xx > 0:
                slope = ss_xy / ss_xx
            else:
                slope = 0.0
        else:
            slope = 0.0

        local_fc = last_admissions + slope * h_weeks
        if not np.isfinite(local_fc):
            local_fc = last_admissions
        local_fc = max(0.0, local_fc)

        last_year_target = target_end_date - pd.Timedelta(days=364)
        last_year_current = last_date - pd.Timedelta(days=364)

        ly_target_val = find_closest_value(df, last_year_target, max_days=21)
        ly_current_val = find_closest_value(df, last_year_current, max_days=21)

        if (
            ly_target_val is not None
            and ly_current_val is not None
            and ly_current_val > 0
        ):
            ratio = ly_target_val / ly_current_val
            seasonal_fc = last_admissions * ratio
            forecast = 0.6 * seasonal_fc + 0.4 * local_fc
        else:
            forecast = local_fc
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    return max(0.0, float(forecast))


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days
    h_weeks = gap_days / 7.0

    forecast = None

    if gap_days <= 28:
        # Short-lag: attempt ETS
        forecast = fit_ets_forecast(df, h_weeks)
    else:
        # Long-lag: attempt ETS only if h_weeks <= 20
        if h_weeks <= 20:
            forecast = fit_ets_forecast(df, h_weeks)
        # If h_weeks > 20, skip ETS and fall through to analog fallback

    # If ETS failed or was skipped, use parent fallback
    if forecast is None:
        forecast = parent_fallback(
            df, target_end_date, gap_days, last_admissions, last_date
        )

    # Final safety: ensure finite nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)
    forecast = max(0.0, forecast)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
