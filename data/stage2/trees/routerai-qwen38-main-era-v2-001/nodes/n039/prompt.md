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

sample_id: n039. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-23516320c3ea41c7bb8971f58d64f854.py", line 155, in <module>
    main()
  File "/workspace/.stage0-23516320c3ea41c7bb8971f58d64f854.py", line 120, in main
    sa_52 = seasonal_analog(dates, values, target_end_date, 52)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-23516320c3ea41c7bb8971f58d64f854.py", line 37, in seasonal_analog
    (dates[mask] - analog_date).astype("timedelta64[D]").astype(float)
     ~~~~~~~~~~~~^~~~~~~~~~~~~
TypeError: unsupported operand type(s) for -: 'numpy.ndarray' and 'Timestamp'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-cb59dd52b2e440dbaef8a2525cd3dfe9.py", line 155, in <module>
    main()
  File "/workspace/.stage0-cb59dd52b2e440dbaef8a2525cd3dfe9.py", line 120, in main
    sa_52 = seasonal_analog(dates, values, target_end_date, 52)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-cb59dd52b2e440dbaef8a2525cd3dfe9.py", line 37, in seasonal_analog
    (dates[mask] - analog_date).astype("timedelta64[D]").astype(float)
     ~~~~~~~~~~~~^~~~~~~~~~~~~
TypeError: unsupported operand type(s) for -: 'numpy.ndarray' and 'Timestamp'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-20758b7be4cd425f83c2961b9da81bc9.py", line 155, in <module>
    main()
  File "/workspace/.stage0-20758b7be4cd425f83c2961b9da81bc9.py", line 120, in main
    sa_52 = seasonal_analog(dates, values, target_end_date, 52)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-20758b7be4cd425f83c2961b9da81bc9.py", line 37, in seasonal_analog
    (dates[mask] - analog_date).astype("timedelta64[D]").astype(float)
     ~~~~~~~~~~~~^~~~~~~~~~~~~
TypeError: unsupported operand type(s) for -: 'numpy.ndarray' and 'Timestamp'

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""Improved seasonal analog forecasting with confidence-weighted multi-year blending.

Improvements over parent:
1. Wider analog search window (35 days) with longer half-life (12 days) for
   more robust matching when data has gaps.
2. Confidence-based weighting: analogs with observations closer to the target
   date receive proportionally higher weight.
3. Smooth gap transition: continuous blend between trend-based and seasonal
   forecasting instead of a hard cutoff at 2 weeks.
4. Higher alpha (0.5) for short-gap exponential smoothing to better track
   rapidly changing flu activity.
5. Mild damped YoY seasonal ratio adjustment for large gaps.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def seasonal_analog(
    dates, values, target_date, weeks_back, window_days=35, half_life=12.0
):
    """Find weighted seasonal analog value at `weeks_back` weeks before target_date.

    Returns (value, confidence) or None if no data found.
    """
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    window_td = np.timedelta64(window_days, "D")

    mask = (dates >= analog_date - window_td) & (dates <= analog_date + window_td)

    if not mask.any():
        return None

    dist_days = np.abs(
        (dates[mask] - analog_date).astype("timedelta64[D]").astype(float)
    )
    weights = np.power(0.5, dist_days / half_life)
    total_weight = weights.sum()

    if total_weight == 0:
        return None

    val = float(np.dot(values[mask], weights) / total_weight)
    # Confidence: 1.0 for exact match, decays with distance to nearest obs
    conf = float(np.power(0.5, dist_days.min() / 14.0))
    return (val, conf)


def yoy_ratio(dates, values, n_pairs=8):
    """Estimate median year-over-year ratio from recent overlapping data."""
    n = len(values)
    if n < 56:
        return 1.0

    ratios = []
    start = max(n - n_pairs, 52)
    for i in range(start, n):
        target_52 = dates[i] - np.timedelta64(364, "D")
        window_td = np.timedelta64(21, "D")
        mask = (dates >= target_52 - window_td) & (dates <= target_52 + window_td)
        # Exclude self
        if i < len(dates):
            mask = mask.copy()
            mask[i] = False
        if mask.any():
            dist = np.abs(
                (dates[mask] - target_52).astype("timedelta64[D]").astype(float)
            )
            w = np.power(0.5, dist / 7.0)
            tw = w.sum()
            if tw > 0:
                analog_val = float(np.dot(values[mask], w) / tw)
                if analog_val > 20:
                    ratios.append(values[i] / analog_val)

    if len(ratios) < 3:
        return 1.0

    return float(np.clip(np.median(ratios), 0.6, 1.5))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = history["date"].to_numpy()
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = pd.Timestamp(dates[-1])
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 3.0:
        # Short gap: recent data dominates
        # Weighted recent observations (exponential, most recent highest)
        n_recent = min(10, n)
        recent_vals = values[-n_recent:]
        # Weights: 0.55^k where k=0 is most recent
        rec_weights = np.power(0.55, np.arange(n_recent - 1, -1, -1))
        rec_weights /= rec_weights.sum()
        recent_pred = float(np.dot(recent_vals, rec_weights))

        # Seasonal analog for blending
        sa = seasonal_analog(dates, values, target_end_date, 52)
        if sa is not None and sa[1] > 0.3:
            # Blend weight on recent: higher for shorter gaps
            w_recent = (
                0.80 if gap_weeks <= 1.0 else (0.70 if gap_weeks <= 2.0 else 0.60)
            )
            prediction = w_recent * recent_pred + (1.0 - w_recent) * sa[0]
        else:
            prediction = recent_pred
    else:
        # Large gap: seasonal analog with confidence weighting
        sa_52 = seasonal_analog(dates, values, target_end_date, 52)
        sa_104 = seasonal_analog(dates, values, target_end_date, 104)
        sa_156 = seasonal_analog(dates, values, target_end_date, 156)

        # Mild YoY adjustment (damped to 25% of the ratio deviation)
        yoy = yoy_ratio(dates, values, n_pairs=8)
        damp = 1.0 + 0.25 * (yoy - 1.0)

        candidates = []
        if sa_52 is not None:
            candidates.append((sa_52[0] * damp, 0.55 * sa_52[1]))
        if sa_104 is not None:
            candidates.append((sa_104[0] * damp, 0.30 * sa_104[1]))
        if sa_156 is not None:
            candidates.append((sa_156[0] * damp, 0.15 * sa_156[1]))

        if candidates:
            total_w = sum(w for _, w in candidates)
            if total_w > 0:
                prediction = sum(v * w for v, w in candidates) / total_w
            else:
                prediction = float(values[-1])
        else:
            prediction = float(values[-1])

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
