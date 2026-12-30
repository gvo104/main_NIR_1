"""
Prior-year same-week seasonal naive for long lags with additive ETS fallback for short lags.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Sort by date, deduplicate.
  3. Compute lag_days = (target_end_date - last_date).days; lag_weeks = lag_days / 7.
  4. If lag_weeks < 12 (short lag): use additive ETS fallback.
     - If target_end_date <= last_date: prediction = last_value.
     - Otherwise: reindex to W-SAT, interpolate/ffill, fit additive seasonal ETS if enough rows,
       else damped trend, else last_value.
  5. If lag_weeks >= 12 (long lag): prior-year same-week seasonal naive.
     - prior_week = target_end_date - 364 days.
     - Search released history for exact prior_week; if absent, use nearest date within 7 days.
     - If found, prediction is that released value.
     - If no date within 7 days, use median of released rows in [prior_week-28d, prior_week+28d].
     - If empty, median of last 12 released rows.
     - If fewer than 3 rows, last_value.
  6. Clamp to >= 0 and write finite JSON.

Applicability:
  - For targets more than 12 weeks after the last released observation, the prior-year same-week
    count provides a direct seasonal anchor that is more reliable than extrapolating trend and
    seasonality over many weeks.
  - For short-lag origins (within 12 weeks), additive ETS provides a reasonable local forecast.

Deviation from parent:
  - Replaces the multiplicative HW approach for long-lag origins with a direct prior-year
    same-week lookup, which is more robust when the forecast horizon is very large (161-203 days).
  - The parent's multiplicative HW extrapolates over many steps, accumulating error; the
    seasonal naive approach directly uses the observed value from the same week last year.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    lag_days = (target_end_date - last_obs_date).days
    lag_weeks = lag_days / 7.0

    if lag_weeks < 12:
        # Short lag: additive ETS fallback
        if target_end_date <= last_obs_date:
            forecast = last_obs_value
        else:
            # Reindex to W-SAT
            first_date = history["date"].iloc[0]
            full_range = pd.date_range(
                start=first_date, end=last_obs_date, freq="W-SAT"
            )
            series = history.set_index("date")["admissions"].reindex(full_range)
            series = series.interpolate(method="linear", limit_direction="both")
            series = series.ffill()
            y = series.values.astype(float)
            n_obs = len(y)
            steps = max(1, (target_end_date - last_obs_date).days // 7)

            if n_obs >= 105:
                try:
                    model = ExponentialSmoothing(
                        y,
                        trend="add",
                        seasonal="add",
                        seasonal_periods=52,
                        initialization_method="estimated",
                    )
                    fit = model.fit()
                    forecast = float(fit.forecast(steps)[-1])
                except Exception:
                    try:
                        model = ExponentialSmoothing(
                            y,
                            trend="add",
                            damped_trend=True,
                            initialization_method="estimated",
                        )
                        fit = model.fit()
                        forecast = float(fit.forecast(steps)[-1])
                    except Exception:
                        forecast = last_obs_value
            else:
                try:
                    model = ExponentialSmoothing(
                        y,
                        trend="add",
                        damped_trend=True,
                        initialization_method="estimated",
                    )
                    fit = model.fit()
                    forecast = float(fit.forecast(steps)[-1])
                except Exception:
                    forecast = last_obs_value
    else:
        # Long lag: prior-year same-week seasonal naive
        prior_week = target_end_date - pd.Timedelta(days=364)

        # Search for exact match
        mask_exact = history["date"] == prior_week
        if mask_exact.any():
            forecast = float(history.loc[mask_exact, "admissions"].iloc[0])
        else:
            # Find nearest date within 7 days
            diffs = (history["date"] - prior_week).abs()
            within_7 = diffs <= pd.Timedelta(days=7)
            if within_7.any():
                nearest_idx = diffs[within_7].idxmin()
                forecast = float(history.loc[nearest_idx, "admissions"])
            else:
                # Median of released rows in [prior_week-28d, prior_week+28d]
                window_mask = (
                    history["date"] >= prior_week - pd.Timedelta(days=28)
                ) & (history["date"] <= prior_week + pd.Timedelta(days=28))
                if window_mask.any():
                    forecast = float(history.loc[window_mask, "admissions"].median())
                else:
                    # Median of last 12 released rows
                    last_12 = history["admissions"].tail(12)
                    if len(last_12) >= 3:
                        forecast = float(last_12.median())
                    else:
                        forecast = last_obs_value

    forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
