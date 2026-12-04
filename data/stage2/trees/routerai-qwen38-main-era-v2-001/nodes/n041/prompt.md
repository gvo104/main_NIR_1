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

sample_id: n041. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 11186.465142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Seasonal analog forecasting with damped year-to-year intensity adjustment.

Improvement over parent: Computes a seasonal ratio from recent observations
compared to their 52-week-prior counterparts, then applies a damped version
of this ratio to adjust the primary 52-week analog. Uses tighter analog
windows (±7 days vs ±21 days) for more precise matching. Blends the adjusted
52-week analog with longer-term analogs (104, 156 weeks) for robustness.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def find_analog(dates, values, target_date, weeks_back, window_days=7):
    """Find the analog value at `weeks_back` weeks before target_date.

    Uses exponential distance weighting within the window.
    """
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    analog_ts = analog_date.to_numpy()
    window = np.timedelta64(window_days, "D")

    mask = (dates >= analog_ts - window) & (dates <= analog_ts + window)

    if not mask.any():
        return None

    dist = np.abs((dates[mask] - analog_ts).astype("timedelta64[D]").astype(float))

    if len(dist) == 1:
        return float(values[mask][0])

    half_life = 3.5
    weights = np.power(0.5, dist / half_life)
    total_w = weights.sum()

    if total_w == 0:
        return float(values[mask][0])

    return float(np.dot(values[mask], weights) / total_w)


def compute_seasonal_ratio(dates, values, n_recent=5):
    """Compute a damped seasonal ratio from recent observations vs 52-week priors."""
    ratios = []
    for i in range(len(values) - 1, max(len(values) - 1 - n_recent, -1), -1):
        d = pd.Timestamp(dates[i])
        prior_date = d - pd.Timedelta(weeks=52)
        prior_val = find_analog(dates, values, prior_date, 0, window_days=7)
        if prior_val is not None and prior_val > 50:
            ratio = values[i] / prior_val
            ratios.append((ratio, i))

    if not ratios:
        return 1.0

    max_idx = len(values) - 1
    weights = [np.power(0.75, max_idx - idx) for _, idx in ratios]
    total_w = sum(weights)
    avg_ratio = sum(r * w for (r, _), w in zip(ratios, weights)) / total_w

    # Damp toward 1.0 to avoid extreme adjustments
    damping = 0.7
    effective_ratio = 1.0 + (avg_ratio - 1.0) * damping

    return float(np.clip(effective_ratio, 0.5, 2.0))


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

    # Compute seasonal analogs for the target date
    analog_52 = find_analog(dates, values, target_end_date, 52, window_days=7)
    analog_104 = find_analog(dates, values, target_end_date, 104, window_days=7)
    analog_156 = find_analog(dates, values, target_end_date, 156, window_days=7)

    # Compute seasonal ratio (year-to-year intensity adjustment)
    ratio = compute_seasonal_ratio(dates, values, n_recent=5)

    if gap_weeks <= 2.0:
        # Short gap: blend exponential smoothing with adjusted seasonal analog
        alpha = 0.4
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level

        if analog_52 is not None:
            adjusted_analog = analog_52 * ratio
            prediction = 0.5 * level + 0.5 * adjusted_analog
        else:
            prediction = level
    else:
        # Large gap: use adjusted seasonal analogs
        candidates = []

        if analog_52 is not None:
            adjusted_52 = analog_52 * ratio
            candidates.append((adjusted_52, 0.65))

        if analog_104 is not None:
            candidates.append((analog_104, 0.25))

        if analog_156 is not None:
            candidates.append((analog_156, 0.10))

        if candidates:
            total_w = sum(w for _, w in candidates)
            prediction = sum(v * w for v, w in candidates) / total_w
        else:
            prediction = float(values[-1])

    if not np.isfinite(prediction):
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
