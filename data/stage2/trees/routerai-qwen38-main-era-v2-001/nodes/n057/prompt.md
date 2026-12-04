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

sample_id: n057. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 11198.234733483849. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved seasonal forecasting with robust trend estimation and quality-based blending.

Key improvements over parent:
1. Wider seasonal anchor kernel (scale=10, cutoff=21) for smoother, more robust
   seasonal level estimation with less sensitivity to individual week noise.
2. Robust trend estimation using all available YoY pairs with level-based and
   recency-based weighting, providing a more stable and representative trend
   estimate than the parent's same-season-only approach.
3. Quality-based blending of 1-year and 2-year predictions based on anchor
   proximity rather than fixed 0.7/0.3 weights.
4. Damped 2-year trend application (exponent 0.8) reflecting partial mean
   reversion over longer horizons.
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

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days

    # --- Seasonal anchor with wider kernel ---
    def get_seasonal_anchor(offset_days, scale=10.0, cutoff=21):
        anchor_date = target_end_date - timedelta(days=offset_days)
        abs_diffs = np.array([abs((d - anchor_date).days) for d in dates])
        w = np.exp(-abs_diffs / scale)
        w[abs_diffs > cutoff] = 0.0
        if w.sum() > 0:
            return float(np.sum(w * vals) / np.sum(w)), float(abs_diffs.min())
        return None, float(abs_diffs.min())

    seasonal_1y, s1_gap = get_seasonal_anchor(364)
    seasonal_2y, s2_gap = get_seasonal_anchor(728)

    # --- Robust level-weighted trend estimation ---
    # Use all available YoY pairs, weighted by year-ago level and recency
    log_ratios = []
    pair_weights = []
    last_date_ord = last_date.toordinal()

    for i in range(n):
        d = dates[i]
        d_ly = d - timedelta(days=364)
        dd = np.array([abs((x - d_ly).days) for x in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= 7 and vals[ci] > 30:
            r = vals[i] / vals[ci]
            if 0.15 < r < 8.0:
                # Level weight: higher year-ago level means more reliable ratio
                level_w = vals[ci] / (vals[ci] + 800.0)
                # Recency weight: exponential decay with half-life ~26 weeks
                recency_days = last_date_ord - dates[i].toordinal()
                recency_w = math.exp(-recency_days / 182.0)
                log_ratios.append(math.log(r))
                pair_weights.append(level_w * recency_w)

    if len(log_ratios) >= 3:
        lw = np.array(log_ratios)
        pw = np.array(pair_weights)
        # Use trimmed weighted mean: discard observations with extreme log ratios
        # weighted by their pair weight (top/bottom 15% by |log_ratio|)
        n_keep = max(2, int(0.85 * len(lw)))
        # Sort by absolute log ratio, keep the middle
        abs_lr = np.abs(lw)
        order = np.argsort(abs_lr)
        keep_idx = order[:n_keep]
        lw_t = lw[keep_idx]
        pw_t = pw[keep_idx]
        trend_ratio = math.exp(float(np.sum(lw_t * pw_t) / np.sum(pw_t)))
        # Clip based on effective sample size
        clip_lo = 0.45 if len(log_ratios) >= 6 else 0.55
        clip_hi = 2.2 if len(log_ratios) >= 6 else 1.8
        trend_ratio = float(np.clip(trend_ratio, clip_lo, clip_hi))
    elif len(log_ratios) == 2:
        lw = np.array(log_ratios)
        trend_ratio = math.exp(float(np.mean(lw)))
        trend_ratio = float(np.clip(trend_ratio, 0.55, 1.8))
    elif len(log_ratios) == 1:
        trend_ratio = float(np.clip(math.exp(log_ratios[0]), 0.6, 1.7))
    else:
        trend_ratio = 1.0

    # --- Prediction ---
    if gap_days <= 14:
        # Recent data is fresh and seasonally aligned
        n_sm = min(4, n)
        recent = vals[-n_sm:]
        w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
        w = w / w.sum()
        pred = float(np.sum(w * recent))
    else:
        # Build predictions from available seasonal anchors
        pred_1y = None
        pred_2y = None

        if seasonal_1y is not None and s1_gap <= 21:
            pred_1y = seasonal_1y * trend_ratio

        if seasonal_2y is not None and s2_gap <= 21:
            # Damped 2-year trend (partial mean reversion over 2 years)
            pred_2y = seasonal_2y * (trend_ratio**0.8)

        if pred_1y is not None and pred_2y is not None:
            # Quality-based blending: closer anchor gets more weight
            # Base preference for 1-year (less accumulated error, ~30% boost)
            q1 = math.exp(-s1_gap / 12.0) * 1.3
            q2 = math.exp(-s2_gap / 12.0)
            total_q = q1 + q2
            pred = (q1 / total_q) * pred_1y + (q2 / total_q) * pred_2y
        elif pred_1y is not None:
            pred = pred_1y
        elif pred_2y is not None:
            pred = pred_2y
        else:
            # No good seasonal anchor; fall back to recent level
            n_sm = min(4, n)
            recent = vals[-n_sm:]
            w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
            w = w / w.sum()
            pred = float(np.sum(w * recent))

    # Safety: ensure prediction is nonnegative and finite
    if not math.isfinite(pred) or pred < 0:
        pred = float(vals[-1]) if n > 0 else 0.0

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
