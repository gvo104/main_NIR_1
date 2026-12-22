"""
Trend on year-over-year ratios for short-lag forecast of weekly NY influenza admissions.

Mechanism:
  - If gap_days <= 28 (short-lag branch):
    1. k = min(6, n). For each of the last k observations at date d_i, find the observation
       closest to d_i - 364 days; call its value ly_i.
    2. Compute ratio_i = value_i / ly_i for each i where ly_i > 0.
    3. If at least 3 valid ratios exist: fit a linear trend (OLS on x=0..m-1 where m is the
       count of valid ratios) to the valid ratios. Project the ratio forward by gap_days/7.0
       steps from the last valid ratio's x-position (m-1). Let projected_ratio be the result.
    4. seasonal_val = value of observation closest to (target_end_date - 364 days).
    5. prediction = projected_ratio * seasonal_val.
    6. Fallback: if fewer than 3 valid ratios, use the parent's exact short-lag logic
       (seasonal ratio + 6-point linear trend on absolute levels, 50/50 blend).
  - If gap_days > 28 (long-lag branch): parent's peak-ratio seasonal scaling unchanged.
  - Final clamp: max(0, prediction). NaN/Inf guard: fall back to seasonal naive.

Applicability:
  - During rapid season onset or decline, the year-over-year ratio itself changes over time.
    Fitting a linear trend to the ratio series captures both seasonal shape and evolving
    inter-seasonal intensity, outperforming the fixed 50/50 blend of raw level trend and
    single-point seasonal ratio. The ratio trend directly models how this year's intensity
    relative to last year is changing, which is the quantity that determines the forecast
    when multiplied by last year's target value.

Deviation from plan: None.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # --- Short-lag branch: trend on year-over-year ratios ---
        n = len(df)
        k = min(6, n)
        last_k_dates = df["date"].iloc[-k:]
        last_k_vals = df["admissions"].iloc[-k:].values.astype(float)

        ratios = []
        for i in range(k):
            d_i = last_k_dates.iloc[i]
            target_ly = d_i - pd.Timedelta(days=364)
            diffs = (df["date"] - target_ly).abs()
            idx = diffs.idxmin()
            ly_i = float(df["admissions"].iloc[idx])
            if ly_i > 0:
                ratios.append(last_k_vals[i] / ly_i)

        m = len(ratios)
        if m >= 3:
            x = np.arange(m, dtype=float)
            y = np.array(ratios, dtype=float)
            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx > 0:
                slope = Sxy / Sxx
                intercept = y_mean - slope * x_mean
                target_x = (m - 1) + gap_days / 7.0
                projected_ratio = intercept + slope * target_x
            else:
                projected_ratio = y[-1]

            # seasonal_val: observation closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_seasonal = (df["date"] - target_last_year).abs()
            idx_seasonal = diffs_seasonal.idxmin()
            seasonal_val = float(df["admissions"].iloc[idx_seasonal])

            prediction = projected_ratio * seasonal_val
        else:
            # Fallback: parent's exact short-lag logic (seasonal ratio + 6-point trend blend)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_seasonal = (df["date"] - target_last_year).abs()
            idx_seasonal = diffs_seasonal.idxmin()
            seasonal_val = float(df["admissions"].iloc[idx_seasonal])

            last_obs_last_year = last_date - pd.Timedelta(days=364)
            diffs_recent = (df["date"] - last_obs_last_year).abs()
            idx_recent = diffs_recent.idxmin()
            recent_last_year = float(df["admissions"].iloc[idx_recent])

            if recent_last_year > 0:
                ratio = last_val / recent_last_year
                seasonal_ratio_pred = seasonal_val * ratio
            else:
                seasonal_ratio_pred = last_val

            if n >= 3:
                k_fb = min(6, n)
                recent = df["admissions"].iloc[-k_fb:].values.astype(float)
                x_fb = np.arange(k_fb, dtype=float)
                x_mean_fb = x_fb.mean()
                y_mean_fb = recent.mean()
                Sxx_fb = np.sum((x_fb - x_mean_fb) ** 2)
                Sxy_fb = np.sum((x_fb - x_mean_fb) * (recent - y_mean_fb))
                if Sxx_fb > 0:
                    slope_fb = Sxy_fb / Sxx_fb
                    intercept_fb = y_mean_fb - slope_fb * x_mean_fb
                    target_idx_fb = (k_fb - 1) + gap_days / 7.0
                    trend_pred = intercept_fb + slope_fb * target_idx_fb
                else:
                    trend_pred = recent[-1]
                trend_pred = max(0.0, trend_pred)
                prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred
            else:
                prediction = seasonal_ratio_pred
    else:
        # --- Long-lag branch: peak-ratio seasonal scaling (unchanged from parent) ---
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_naive = float(df["admissions"].iloc[idx])

        n = len(df)
        if n >= 40:
            this_year_size = min(40, n)
            this_year_window = (
                df["admissions"].iloc[-this_year_size:].values.astype(float)
            )
            this_year_peak = float(np.max(this_year_window))

            ly_size = min(40, n - 40)
            this_year_start = n - this_year_size
            last_year_window = (
                df["admissions"]
                .iloc[this_year_start - ly_size : this_year_start]
                .values.astype(float)
            )
            last_year_peak = float(np.max(last_year_window))

            if last_year_peak > 0:
                peak_ratio = this_year_peak / last_year_peak
                prediction = seasonal_naive * peak_ratio
            else:
                prediction = seasonal_naive
        else:
            prediction = seasonal_naive

    prediction = max(0.0, prediction)

    # Guard against NaN/Inf
    if not np.isfinite(prediction):
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = max(0.0, float(df["admissions"].iloc[idx]))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
