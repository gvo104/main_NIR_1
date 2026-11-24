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

sample_id: n027. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10534.8303372519. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Improved seasonal forecasting with season-aware trend estimation and multi-year blending.

Key improvements over parent:
1. Season-aware trend ratio: estimates YoY trend from same-season year-ago pairs
   (within ~7 weeks of the target season) rather than just the most recent weeks,
   making it robust when the last observation is far from the target date in a
   different season.
2. Multi-year prediction blending: combines 1-year and 2-year seasonal
   predictions when both anchors are available, reducing estimation variance.
3. Tighter seasonal anchor kernel (scale=7, cutoff=14) for more precise
   seasonal matching with less contamination from adjacent weeks.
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

    # --- Seasonal anchor: weighted average near target - offset ---
    def get_seasonal_anchor(offset_days, scale=7.0, cutoff=14):
        anchor_date = target_end_date - timedelta(days=offset_days)
        abs_diffs = np.array([abs((d - anchor_date).days) for d in dates])
        w = np.exp(-abs_diffs / scale)
        w[abs_diffs > cutoff] = 0.0
        if w.sum() > 0:
            return float(np.sum(w * vals) / np.sum(w)), float(abs_diffs.min())
        return None, float(abs_diffs.min())

    seasonal_1y, s1_gap = get_seasonal_anchor(364)
    seasonal_2y, s2_gap = get_seasonal_anchor(728)

    # --- Season-aware trend ratio ---
    # Primary: pairs in the same season as the target (within 49 days of target-364)
    # This ensures the trend reflects the relevant season, not just recent weeks.
    target_season = target_end_date - timedelta(days=364)

    log_ratios_season = []
    ratio_weights_season = []

    for i in range(n):
        d = dates[i]
        dist = abs((d - target_season).days)
        if dist <= 49:
            d_ly = d - timedelta(days=364)
            dd = np.array([abs((x - d_ly).days) for x in dates])
            ci = int(np.argmin(dd))
            if dd[ci] <= 7 and vals[ci] > 20:
                r = vals[i] / vals[ci]
                if 0.1 < r < 10.0:
                    log_ratios_season.append(math.log(r))
                    ratio_weights_season.append(float(vals[ci]))

    # Fallback: most recent pairs
    log_ratios_recent = []
    ratio_weights_recent = []
    max_lookback = min(12, n)
    for i in range(n - 1, max(n - 1 - max_lookback, -1), -1):
        rd = dates[i]
        rd_ly = rd - timedelta(days=364)
        dd = np.array([abs((x - rd_ly).days) for x in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= 7 and vals[ci] > 20:
            r = vals[i] / vals[ci]
            if 0.1 < r < 10.0:
                log_ratios_recent.append(math.log(r))
                ratio_weights_recent.append(float(vals[ci]))

    # Compute trend ratio with appropriate clipping based on sample size
    if len(log_ratios_season) >= 2:
        lw = np.array(log_ratios_season)
        rw = np.array(ratio_weights_season)
        trend_ratio = math.exp(float(np.sum(lw * rw) / np.sum(rw)))
        clip_lo = 0.4 if len(log_ratios_season) >= 4 else 0.5
        clip_hi = 2.5 if len(log_ratios_season) >= 4 else 2.0
        trend_ratio = float(np.clip(trend_ratio, clip_lo, clip_hi))
    elif len(log_ratios_recent) >= 2:
        lw = np.array(log_ratios_recent)
        rw = np.array(ratio_weights_recent)
        trend_ratio = math.exp(float(np.sum(lw * rw) / np.sum(rw)))
        clip_lo = 0.5 if len(log_ratios_recent) >= 4 else 0.6
        clip_hi = 2.0 if len(log_ratios_recent) >= 4 else 1.8
        trend_ratio = float(np.clip(trend_ratio, clip_lo, clip_hi))
    elif len(log_ratios_season) == 1:
        trend_ratio = float(np.clip(math.exp(log_ratios_season[0]), 0.6, 1.7))
    elif len(log_ratios_recent) == 1:
        trend_ratio = float(np.clip(math.exp(log_ratios_recent[0]), 0.6, 1.7))
    else:
        trend_ratio = 1.0

    # --- Prediction ---
    if gap_days <= 14:
        # Recent data is fresh and seasonally aligned; use recency-weighted average
        n_sm = min(4, n)
        recent = vals[-n_sm:]
        w = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
        w = w / w.sum()
        pred = float(np.sum(w * recent))
    else:
        # Build predictions from available seasonal anchors
        pred_1y = None
        pred_2y = None

        if seasonal_1y is not None and s1_gap <= 14:
            pred_1y = seasonal_1y * trend_ratio

        if seasonal_2y is not None and s2_gap <= 14:
            # Damped 2-year trend application (assumes partial mean reversion)
            pred_2y = seasonal_2y * (trend_ratio**1.5)

        if pred_1y is not None and pred_2y is not None:
            # Blend: weight 1-year prediction more heavily (less accumulated error)
            pred = 0.7 * pred_1y + 0.3 * pred_2y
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
