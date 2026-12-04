

```python
"""Seasonal momentum forecasting: predicts target value by applying last year's
change over the exact gap period to the current value, blended with trend-adjusted
seasonal level. The key improvement over the parent is using the exact multi-week
seasonal change ratio (ly_target/ly_current) rather than fixed-tier logic, providing
smoother and more accurate predictions across all gap sizes. For small gaps the
momentum signal dominates; for large gaps the seasonal anchor with trend correction
dominates, with adaptive blending based on match quality."""

import csv
import json
import math
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def find_weighted_value(dates, vals, target_date, sigma=5.0, max_dist=14):
    """Gaussian-weighted average of values near target_date."""
    dists = np.array([abs((d - target_date).days) for d in dates])
    w = np.exp(-(dists ** 2) / (2 * sigma ** 2))
    w[dists > max_dist] = 0.0
    if w.sum() > 0:
        return float(np.sum(w * vals) / np.sum(w)), float(dists.min())
    else:
        idx = int(np.argmin(dists))
        return float(vals[idx]), float(dists.min())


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

    # --- Seasonal momentum: last year's change over the exact gap ---
    ly_cur = last_date - timedelta(days=364)
    ly_tgt = target_end_date - timedelta(days=364)
    v_cur, g_cur = find_weighted_value(dates, vals, ly_cur, sigma=5.0, max_dist=14)
    v_tgt, g_tgt = find_weighted_value(dates, vals, ly_tgt, sigma=5.0, max_dist=14)

    # Match quality score
    mq = 1.0
    if g_cur > 7:
        mq *= 0.7
    if g_tgt > 7:
        mq *= 0.7
    if v_cur < 30:
        mq *= 0.5
    if v_tgt < 30:
        mq *= 0.5

    if v_cur > 30 and v_tgt > 30:
        smom = float(np.clip(v_tgt / v_cur, 0.25, 4.0))
    else:
        smom = 1.0

    # --- Trend estimation from YoY ratios ---
    tdoy = target_end_date.timetuple().tm_yday
    lr, rw = [], []
    for i in range(n):
        rd = dates[i]
        rd_ly = rd - timedelta(days=364)
        dd = np.array([abs((d - rd_ly).days) for d in dates])
        ci = int(np.argmin(dd))
        if dd[ci] <= 7 and vals[ci] > 50:
            r = vals[i] / vals[ci]
            if 0.1 < r < 10.0:
                ddoy = abs(rd.timetuple().tm_yday - tdoy)
                ddoy = min(ddoy, 365 - ddoy)
                sw = math.exp(-(ddoy ** 2) / 5000)
                mw = min(vals[ci], 5000.0) / 5000.0
                rec_w = math.exp(-(n - 1 - i) / 35.0)
                tw = sw * mw * rec_w
                if tw > 0.01:
                    lr.append(math.log(r))
                    rw.append(tw)

    if len(lr) > 12:
        lr, rw = lr[-12:], rw[-12:]

    if len(lr) >= 4:
        a, b = np.array(lr), np.array(rw)
        o = np.argsort(a)
        a, b = a[o], b[o]
        cw = np.cumsum(b)
        mi = min(int(np.searchsorted(cw, cw[-1] / 2)), len(a) - 1)
        rt = math.exp(float(a[mi]))
    elif len(lr) >= 2:
        a, b = np.array(lr), np.array(rw)
        rt = math.exp(float(np.sum(a * b) / np.sum(b)))
    elif len(lr) == 1:
        rt = math.exp(lr[0])
    else:
        rt = 1.0

    # Shrinkage toward 1.0
    tr = 1.0 + 0.55 * (rt - 1.0)
    tr = float(np.clip(tr, 0.65, 1.4))

    # --- Seasonal anchor (absolute level from last year at target time) ---
    seas, sgap = find_weighted_value(dates, vals, ly_tgt, sigma=7.0, max_dist=21)

    # --- Recent level (robust median) ---
    nr = min(4, n)
    rec = float(np.median(vals[-nr:]))

    # --- Candidate predictions ---
    mom_p = float(vals[-1]) * smom
    seas_p = seas * tr

    # --- Adaptive blend based on gap and match quality ---
    if gap_days <= 7:
        # Fresh data: momentum dominates
        wm = 0.65 * mq + 0.20
        wm = min(wm, 0.85)
        pred = wm * mom_p + (1.0 - wm) * seas_p
    elif gap_days <= 28:
        # Moderate gap: all three contribute
        wm = 0.30 * mq
        ws = 0.50
        wr = max(0.10, 1.0 - wm - ws)
        tot = wm + ws + wr
        pred = (wm * mom_p + ws * seas_p + wr * rec) / tot
    else:
        # Large gap: seasonal anchor dominates
        ws = 0.75
        wm = 0.15 * mq
        wr = max(0.05, 1.0 - ws - wm)
        tot = ws + wm + wr
        pred = (ws * seas_p + wm * mom_p + wr * rec) / tot

    pred = max(0.0, pred)

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```