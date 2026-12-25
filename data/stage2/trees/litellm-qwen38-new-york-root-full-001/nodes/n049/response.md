

```python
"""
Median multi-point seasonal ratio for long-lag forecast of weekly NY influenza admissions.

Mechanism:
  - If gap_days <= 28 (short-lag branch): same as parent (seasonal ratio + 6-point linear
    trend, 50/50 blend).
  - If gap_days > 28 (long-lag branch):
    1. seasonal_naive: observation closest to target_end_date - 364 days.
    2. Take the last m = min(10, n) observations.
    3. For each observation at date d_i, find the observation closest to d_i - 364 days;
       call its value ly_i.
    4. Compute ratio_i = value_i / ly_i for each i where ly_i > 0.
    5. If at least 3 valid ratios exist: scaling = median(valid_ratios).
       prediction = seasonal_naive * scaling.
    6. Fallback: if fewer than 3 valid ratios, use the parent's peak-ratio logic
       (this_year_peak / last_year_peak over 40-week windows).
  - Final clamp: max(0, prediction).
  - NaN/Inf guard: fall back to seasonal_naive.

Applicability:
  - Long gaps: The last observation is from the tail of the current flu season and the target
    falls in the early period of the next season. The median of multiple year-over-year ratios
    at the tail of the season provides a more robust estimate of inter-seasonal intensity
    scaling than a single peak ratio, reducing variance when the peak is atypical or the
    window boundary cuts the season asymmetrically.
  - Short gaps: The seasonal ratio captures proportional year-over-year shape, while the
    linear trend captures recent momentum.

Deviation from plan: None. The implementation follows the direction exactly.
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
        # --- Short-lag branch: seasonal ratio + trend blend (same as parent) ---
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

        n = len(df)
        if n >= 3:
            k = min(6, n)
            recent = df["admissions"].iloc[-k:].values.astype(float)
            x = np.arange(k, dtype=float)

            x_mean = x.mean()
            y_mean = recent.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (recent - y_mean))

            if Sxx > 0:
                slope = Sxy / Sxx
                intercept = y_mean - slope * x_mean
                target_idx = (k - 1) + gap_days / 7.0
                trend_pred = intercept + slope * target_idx
            else:
                trend_pred = recent[-1]

            trend_pred = max(0.0, trend_pred)
            prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred
        else:
            prediction = seasonal_ratio_pred
    else:
        # --- Long-lag branch: median multi-point seasonal ratio ---
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_naive = float(df["admissions"].iloc[idx])

        n = len(df)
        m = min(10, n)
        tail_dates = df["date"].iloc[-m:]
        tail_vals = df["admissions"].iloc[-m:].values.astype(float)

        valid_ratios = []
        for i in range(m):
            d_i = tail_dates.iloc[i]
            target_ly = d_i - pd.Timedelta(days=364)
            diffs_ly = (df["date"] - target_ly).abs()
            idx_ly = diffs_ly.idxmin()
            ly_i = float(df["admissions"].iloc[idx_ly])
            if ly_i > 0:
                valid_ratios.append(tail_vals[i] / ly_i)

        if len(valid_ratios) >= 3:
            scaling = float(np.median(valid_ratios))
            prediction = seasonal_naive * scaling
        else:
            # Fallback: parent's peak-ratio logic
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
```