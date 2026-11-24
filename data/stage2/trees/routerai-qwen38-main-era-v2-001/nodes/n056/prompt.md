# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n056. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10549.774375949. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved seasonal forecasting with local linear shape extrapolation and robust trend estimation.

Key improvements over parent:
1. Local linear seasonal anchor: fits a weighted linear model to the seasonal pattern
   around the target, capturing the local slope (rising/falling) rather than just
   a flat weighted average. Reduces error when the target falls in a changing part
   of the season.
2. Robust trend ratio: uses proximity-weighted trimmed mean of year-over-year log
   ratios, more robust to outliers than the parent's simple weighted mean.
3. Adaptive multi-year blending: blend weights determined by anchor quality
   (proximity to ideal date) rather than fixed 0.7/0.3.
"""

import csv
import json
import math
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def main():
    with open("input/history.csv", newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))

    with open("input/task.json", encoding="utf-8") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    vals = np.array([float(r["admissions"]) for r in history])
    n = len(vals)

    base_date = dates[0]
    date_days = np.array([(d - base_date).days for d in dates], dtype=float)
    target_days = (target_end_date - base_date).days

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days

    # --- Local linear seasonal anchor ---
    def get_seasonal_anchor(offset_days, window=28):
        """Get seasonal anchor using local weighted linear fit around the anchor date."""
        anchor_days = target_days - offset_days
        dists = np.abs(date_days - anchor_days)
        mask = dists <= window

        if mask.sum() == 0:
            return None, float(dists.min())

        x = date_days[mask]
        y = vals[mask]
        d = dists[mask]

        if len(x) == 1:
            return float(y[0]), float(d[0])

        # Weighted linear regression
        w = np.exp(-d / 10.0)
        w_sum = np.sum(w)
        if w_sum <= 0:
            return None, float(d[0])

        x_w = np.sum(w * x) / w_sum
        y_w = np.sum(w * y) / w_sum
        Sxx = np.sum(w * (x - x_w) ** 2)
        Sxy = np.sum(w * (x - x_w) * (y - y_w))

        if Sxx > 1e-6:
            slope = Sxy / Sxx
            intercept = y_w - slope * x_w
            pred = intercept + slope * anchor_days
            # Sanity check: if extrapolation is extreme, fall back to weighted mean
            if y_w > 0 and (pred < 0.2 * y_w or pred > 5.0 * y_w):
                pred = y_w
        else:
            pred = y_w

        return float(max(0.0, pred)), float(d.min())

    seasonal_1y, s1_gap = get_seasonal_anchor(364)
    seasonal_2y, s2_gap = get_seasonal_anchor(728)

    # --- Robust trend ratio ---
    target_season_days = target_days - 364

    log_ratios = []
    pair_dists = []

    for i in range(n):
        d_i = date_days[i]
        d_ly = d_i - 364
        dists_ly = np.abs(date_days - d_ly)
        ci = int(np.argmin(dists_ly))
        if dists_ly[ci] <= 7 and vals[ci] > 20 and vals[i] > 20:
            r = vals[i] / vals[ci]
            if 0.1 < r < 10.0:
                log_ratios.append(math.log(r))
                pair_dists.append(abs(d_i - target_season_days))

    if len(log_ratios) >= 2:
        lr_arr = np.array(log_ratios)
        dist_arr = np.array(pair_dists)
        weights = np.exp(-dist_arr / 50.0)

        # Trimmed weighted mean: use top 75% by weight
        sorted_idx = np.argsort(-weights)
        lr_sorted = lr_arr[sorted_idx]
        w_sorted = weights[sorted_idx]
        cum_w = np.cumsum(w_sorted)
        n_use = max(2, int(np.searchsorted(cum_w, 0.75 * cum_w[-1])))
        n_use = min(n_use, len(lr_sorted))

        w_use = w_sorted[:n_use]
        lr_use = lr_sorted[:n_use]
        trend_ratio = math.exp(float(np.sum(lr_use * w_use) / np.sum(w_use)))

        n_eff = len(log_ratios)
        if n_eff >= 8:
            clip_lo, clip_hi = 0.3, 3.5
        elif n_eff >= 5:
            clip_lo, clip_hi = 0.4, 2.8
        elif n_eff >= 3:
            clip_lo, clip_hi = 0.5, 2.2
        else:
            clip_lo, clip_hi = 0.6, 1.8
        trend_ratio = float(np.clip(trend_ratio, clip_lo, clip_hi))
    elif len(log_ratios) == 1:
        trend_ratio = float(np.clip(math.exp(log_ratios[0]), 0.5, 2.0))
    else:
        trend_ratio = 1.0

    # --- Prediction ---
    if gap_days <= 14:
        n_sm = min(4, n)
        recent = vals[-n_sm:]
        w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
        w = w / w.sum()
        pred = float(np.sum(w * recent))
    else:
        pred_1y = None
        pred_2y = None

        if seasonal_1y is not None and s1_gap <= 21:
            pred_1y = seasonal_1y * trend_ratio

        if seasonal_2y is not None and s2_gap <= 21:
            pred_2y = seasonal_2y * (trend_ratio**1.5)

        if pred_1y is not None and pred_2y is not None:
            q1 = math.exp(-s1_gap / 7.0)
            q2 = math.exp(-s2_gap / 7.0)
            w1 = q1 / (q1 + q2)
            w2 = q2 / (q1 + q2)
            w1 = max(w1, 0.4)
            w2 = 1.0 - w1
            pred = w1 * pred_1y + w2 * pred_2y
        elif pred_1y is not None:
            pred = pred_1y
        elif pred_2y is not None:
            pred = pred_2y
        else:
            n_sm = min(4, n)
            recent = vals[-n_sm:]
            w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
            w = w / w.sum()
            pred = float(np.sum(w * recent))

    pred = max(0.0, pred)

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
