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

sample_id: n062. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 8104.481004399537. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved seasonal forecasting with multi-year anchors and robust trend blending.

Key improvements over parent:
1. Multi-year seasonal anchors (1y, 2y, 3y) with recency-weighted averaging for stability
2. Robust trend estimation blending weighted median and mean of YoY log-ratios
3. Smooth adaptive blending between recent-level and seasonal-trend based on gap
4. Wider YoY matching window (14 days) with lower denominator threshold for more ratio pairs
5. Direct multi-year ratios (2y, 3y) as additional trend signals with gap-dependent weights
6. Less aggressive shrinkage (0.35) with wider clip to preserve signal in strong-trend regimes
"""

import csv
import json
import math
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def get_seasonal_anchor(dates, vals, target, years_ago, window=14, sigma=8.0):
    """Get proximity-weighted seasonal value for a given year offset."""
    target_date = target - timedelta(days=364 * years_ago)
    abs_diffs = np.array([abs((d - target_date).days) for d in dates])
    w = np.exp(-abs_diffs / sigma)
    w[abs_diffs > window] = 0.0
    if w.sum() > 0:
        val = float(np.sum(w * vals) / np.sum(w))
        gap = float(abs_diffs.min())
        return val, gap
    return None, 999


def compute_yoy_ratios(dates, vals, target_doy, match_window=14, min_denom=20):
    """Compute YoY log-ratios with season-matched weighting."""
    n = len(vals)
    log_ratios = []
    ratio_weights = []

    for i in range(n):
        rd = dates[i]
        rd_ly = rd - timedelta(days=364)
        dd = np.array([abs((d - rd_ly).days) for d in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= match_window and vals[ci] > min_denom:
            r = vals[i] / vals[ci]
            if r > 0:
                rd_doy = rd.timetuple().tm_yday
                doy_diff = abs(rd_doy - target_doy)
                doy_diff = min(doy_diff, 365 - doy_diff)
                season_w = math.exp(-(doy_diff**2) / (2 * 45.0**2))
                mag_w = min(vals[ci], 3500.0) / 3500.0
                recency_w = math.exp(-(n - 1 - i) / 35.0)
                total_w = season_w * mag_w * recency_w
                if total_w > 0.003:
                    log_ratios.append(math.log(r))
                    ratio_weights.append(total_w)

    return log_ratios, ratio_weights


def robust_trend(log_ratios, ratio_weights):
    """Compute robust trend from log-ratios using blend of weighted median and mean."""
    if len(log_ratios) == 0:
        return 1.0
    if len(log_ratios) == 1:
        return math.exp(log_ratios[0])

    lw = np.array(log_ratios)
    rw = np.array(ratio_weights)

    # Weighted mean
    trend_mean = float(np.sum(lw * rw) / np.sum(rw))

    # Weighted median
    sorted_idx = np.argsort(lw)
    sorted_w = rw[sorted_idx]
    cumulative_w = np.cumsum(sorted_w) / np.sum(sorted_w)
    median_idx = int(np.searchsorted(cumulative_w, 0.5))
    median_idx = min(median_idx, len(lw) - 1)
    trend_median = lw[sorted_idx[median_idx]]

    # Blend: more weight to median for robustness when many ratios
    if len(log_ratios) >= 5:
        alpha = 0.6  # More weight on median
    elif len(log_ratios) >= 3:
        alpha = 0.5
    else:
        alpha = 0.3

    combined_log = alpha * trend_median + (1 - alpha) * trend_mean
    return math.exp(combined_log)


def main():
    with open("input/history.csv", newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))

    with open("input/task.json", encoding="utf-8") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    vals = np.array([float(r["admissions"]) for r in history])
    n = len(vals)

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days
    target_doy = target_end_date.timetuple().tm_yday

    # --- Multi-year seasonal anchors ---
    seasonal_1y, gap_1y = get_seasonal_anchor(dates, vals, target_end_date, 1)
    seasonal_2y, gap_2y = get_seasonal_anchor(dates, vals, target_end_date, 2)
    seasonal_3y, gap_3y = get_seasonal_anchor(dates, vals, target_end_date, 3)

    # --- Trend estimation ---
    log_ratios, ratio_weights = compute_yoy_ratios(dates, vals, target_doy)
    raw_trend = robust_trend(log_ratios, ratio_weights)

    # Direct multi-year ratios as additional trend signals
    trend_signals = [raw_trend]
    signal_weights = [1.0]

    if seasonal_1y is not None and seasonal_2y is not None and seasonal_2y > 20:
        direct_2y = float(np.clip(seasonal_1y / seasonal_2y, 0.3, 3.0))
        w_2y = 0.7 if gap_2y <= 7 else 0.35
        trend_signals.append(direct_2y)
        signal_weights.append(w_2y)

    if seasonal_1y is not None and seasonal_3y is not None and seasonal_3y > 20:
        direct_3y_raw = float(np.clip(seasonal_1y / seasonal_3y, 0.2, 4.0))
        direct_3y = direct_3y_raw**0.5  # Convert 2-year trend to 1-year
        w_3y = 0.4 if gap_3y <= 7 else 0.15
        trend_signals.append(direct_3y)
        signal_weights.append(w_3y)

    combined_trend = float(
        np.sum(np.array(trend_signals) * np.array(signal_weights))
        / np.sum(signal_weights)
    )

    # Shrinkage toward 1.0
    lambda_shrink = 0.35
    trend_ratio = 1.0 + lambda_shrink * (combined_trend - 1.0)
    trend_ratio = float(np.clip(trend_ratio, 0.4, 2.5))

    # --- Multi-year seasonal base ---
    seasonal_components = []
    seasonal_comp_weights = []

    if seasonal_1y is not None:
        seasonal_components.append(seasonal_1y)
        seasonal_comp_weights.append(1.0)
    if seasonal_2y is not None:
        seasonal_components.append(seasonal_2y)
        seasonal_comp_weights.append(0.45)
    if seasonal_3y is not None:
        seasonal_components.append(seasonal_3y)
        seasonal_comp_weights.append(0.2)

    if seasonal_components:
        multi_year_seasonal = float(
            np.sum(np.array(seasonal_components) * np.array(seasonal_comp_weights))
            / np.sum(seasonal_comp_weights)
        )
    else:
        multi_year_seasonal = None

    # --- Recent level ---
    n_sm = min(4, n)
    recent = vals[-n_sm:]
    if n_sm >= 2:
        w_recent = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
        w_recent = w_recent / w_recent.sum()
        recent_level = float(np.sum(w_recent * recent))
    else:
        recent_level = float(recent[0])

    # --- Seasonal prediction ---
    if seasonal_1y is not None and gap_1y <= 14:
        seasonal_pred = seasonal_1y * trend_ratio
    elif multi_year_seasonal is not None:
        # Use multi-year base; apply trend only partially since older data is noisier
        seasonal_pred = multi_year_seasonal * (1.0 + 0.5 * (trend_ratio - 1.0))
    else:
        seasonal_pred = recent_level

    # --- Adaptive blending based on gap ---
    # When gap is very small, recent values dominate (they're already in-season)
    # When gap is large, seasonal prediction dominates
    if gap_days <= 7:
        blend_w_recent = 0.75
    elif gap_days <= 14:
        blend_w_recent = 0.55
    elif gap_days <= 28:
        blend_w_recent = 0.30
    elif gap_days <= 56:
        blend_w_recent = 0.10
    else:
        blend_w_recent = 0.0

    pred = blend_w_recent * recent_level + (1.0 - blend_w_recent) * seasonal_pred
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
