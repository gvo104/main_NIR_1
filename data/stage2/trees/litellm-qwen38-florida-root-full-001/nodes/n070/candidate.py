"""
Additive Holt-Winters + Seasonal Ratio Ensemble with Improved Long-Lag Handling.

Mechanism:
- Short lag (gap <= 60 days):
  (a) If n_obs >= 104, fit statsmodels ExponentialSmoothing with trend='add',
      seasonal='add', seasonal_periods=52, initialization_method='estimated'.
      Get hw_forecast = fitted.forecast(h)[-1] where h = max(1, round(gap/7)).
  (b) Compute seasonal_ratio: find row_a closest to last_date-364 (max_diff=14d),
      row_b closest to target_end_date-364 (max_diff=14d);
      ratio = val_b/val_a if val_a>0 else 1.0;
      ratio_forecast = last_value * ratio.
  (c) If both hw_forecast and ratio_forecast are finite and positive:
      prediction = 0.5 * hw_forecast + 0.5 * ratio_forecast.
  (d) If only one available, use it.
  (e) Fallback: last_value.
- Long lag (gap > 60 days):
  (a) recent_mean = mean of last min(4, n_obs) values.
  (b) Find row_a closest to last_date-364, row_b closest to target_end_date-364 (max_diff=14d).
  (c) If both found and val_a > 0: prediction = recent_mean * (val_b / val_a).
  (d) Else fallback to raw annual analogue (value at target_end_date - 364).
  (e) Else fallback to median.
- Clamp: prediction = max(0.0, prediction).

Rationale: The parent (multiplicative HW, MAE 441.57) regressed significantly from
additive HW (369.87), indicating multiplicative seasonality is inappropriate.
Both additive HW and seasonal ratio score ~370, suggesting their errors are
partially uncorrelated and an ensemble could improve. The long-lag origins use
raw annual analogue in the parent, which doesn't track the current epidemic level;
scaling the recent mean by the seasonal ratio is expected to reduce MAE there.

Deviation from direction: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest(df, target_date, max_diff_days=14):
    """Find the row index in df whose date is closest to target_date within max_diff_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_diff_days:
        return idx
    return None


def compute_seasonal_ratio_forecast(df, last_date, last_value, target_end_date):
    """Compute seasonal ratio forecast: last_value * (val_b / val_a).
    Returns None if either reference row cannot be found.
    """
    row_a_target = last_date - pd.Timedelta(days=364)
    row_b_target = target_end_date - pd.Timedelta(days=364)

    idx_a = find_closest(df, row_a_target, max_diff_days=14)
    idx_b = find_closest(df, row_b_target, max_diff_days=14)

    if idx_a is not None and idx_b is not None:
        row_a_value = float(df.iloc[idx_a]["admissions"])
        row_b_value = float(df.iloc[idx_b]["admissions"])
        if row_a_value > 0:
            ratio = row_b_value / row_a_value
            return last_value * ratio
        else:
            # val_a <= 0: ratio = 1.0 per direction
            return last_value
    else:
        return None


def try_additive_hw(series, h):
    """Try fitting additive HW and return forecast at step h, or None on failure."""
    try:
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=52,
            initialization_method="estimated",
        )
        fitted = model.fit()
        fcst_array = fitted.forecast(h)
        prediction = float(fcst_array[-1])
        if np.isfinite(prediction) and prediction > 0:
            return prediction
    except Exception:
        pass
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])
    n_obs = len(df)

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: blend additive HW with seasonal ratio
        hw_forecast = None
        ratio_forecast = None

        # (a) Additive HW
        if n_obs >= 104:
            h = max(1, int(round(gap / 7)))
            series = df["admissions"].values.astype(float)
            hw_forecast = try_additive_hw(series, h)

        # (b) Seasonal ratio
        ratio_forecast = compute_seasonal_ratio_forecast(
            df, last_date, last_value, target_end_date
        )

        # (c) Blend if both are finite and positive
        if (
            hw_forecast is not None
            and ratio_forecast is not None
            and np.isfinite(hw_forecast)
            and hw_forecast > 0
            and np.isfinite(ratio_forecast)
            and ratio_forecast > 0
        ):
            prediction = 0.5 * hw_forecast + 0.5 * ratio_forecast
        elif hw_forecast is not None and np.isfinite(hw_forecast) and hw_forecast > 0:
            # (d) Only HW available
            prediction = hw_forecast
        elif (
            ratio_forecast is not None
            and np.isfinite(ratio_forecast)
            and ratio_forecast > 0
        ):
            # (d) Only ratio available
            prediction = ratio_forecast
        else:
            # (e) Fallback
            prediction = last_value
    else:
        # Long lag: scale recent mean by seasonal ratio
        # (a) recent_mean
        recent_mean = float(df["admissions"].iloc[-min(4, n_obs) :].mean())

        # (b) Find row_a and row_b
        row_a_target = last_date - pd.Timedelta(days=364)
        row_b_target = target_end_date - pd.Timedelta(days=364)

        idx_a = find_closest(df, row_a_target, max_diff_days=14)
        idx_b = find_closest(df, row_b_target, max_diff_days=14)

        # (c) If both found and val_a > 0
        if idx_a is not None and idx_b is not None:
            row_a_value = float(df.iloc[idx_a]["admissions"])
            row_b_value = float(df.iloc[idx_b]["admissions"])
            if row_a_value > 0:
                prediction = recent_mean * (row_b_value / row_a_value)
            else:
                # (d) Fallback to raw annual analogue
                analogue_target = target_end_date - pd.Timedelta(days=364)
                idx = find_closest(df, analogue_target, max_diff_days=14)
                if idx is not None:
                    prediction = float(df.iloc[idx]["admissions"])
                else:
                    # (e) Fallback to median
                    prediction = float(np.median(df["admissions"].values))
        else:
            # (d) Fallback to raw annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=364)
            idx = find_closest(df, analogue_target, max_diff_days=14)
            if idx is not None:
                prediction = float(df.iloc[idx]["admissions"])
            else:
                # (e) Fallback to median
                prediction = float(np.median(df["admissions"].values))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
