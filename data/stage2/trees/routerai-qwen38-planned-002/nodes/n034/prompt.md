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

sample_id: n034. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "Replacing trend extrapolation with an exponentially-weighted median of the most recent 12 deseasonalized observations eliminates all extrapolation risk while still adapting to recent level shifts. Multiplying this robust level by the circular-kernel smoothed seasonal index for the target week yields a forecast that tracks the current regime without assuming linear drift, expected to achieve MAE near or below the 6333 persistence baseline.", "implementation_instructions": "1. Load history.csv and task.json as in the parent. 2. Compute ISO weeks, overall median, and circular-kernel smoothed seasonal indices (kernel [0.1,0.2,0.4,0.2,0.1]) exactly as in the parent. 3. Deseasonalize: deseasonalized = values / smoothed_per_obs. 4. Take the last min(12, n) deseasonalized values. 5. Assign exponential decay weights: w_i = 0.85^(n_recent - 1 - i) for i=0..n_recent-1 (most recent gets weight 1.0, each older observation gets 0.85x the next). 6. Compute weighted median: sort deseasonalized values by weight, find the value where cumulative weight reaches 0.5 * total_weight. Implement via np.searchsorted on cumulative sorted weights. 7. If n < 4, fall back to the last deseasonalized value. 8. idx_target = smoothed[target_week_mapped - 1]; if nan or <=0 set to 1.0. 9. prediction = max(0.0, weighted_median_level * idx_target). 10. Write to working/prediction.json. No trend fitting, no log transform, no extrapolation.", "rationale": "The two best ancestors are persistence (n000, MAE 6333) and circular-kernel seasonal indices (n007, MAE 6357), both of which avoid trend extrapolation. The trend approach (n016, MAE 13908) is catastrophically worse, indicating that linear extrapolation over large gaps introduces more error than signal. A weighted recent level is a natural improvement over pure persistence: it incorporates multiple recent observations for robustness and gives more weight to the latest values to capture level shifts, but it never projects beyond the data. This is a fundamentally different level-estimation mechanism from the parent's trend extrapolation.", "title": "Weighted recent deseasonalized level with smoothed seasonal index"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 13908.22022738318. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Log-linear trend extrapolation on deseasonalized data.
Fits a linear trend to log-deseasonalized values and extrapolates to the
target date, capturing systematic drift in the underlying admission level.
The circular-kernel smoothed seasonal indices from the parent are retained
for the seasonal adjustment. This improves forecasts at origins with large
gaps where the level may have shifted relative to the last observation."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)

    overall_median = np.median(values)
    if overall_median <= 0:
        return max(0.0, float(values[-1]))

    # Map week 53 to week 1 for 52-week circular indexing
    iso_weeks_mapped = np.where(iso_weeks == 53, 1, iso_weeks)
    target_week_mapped = 1 if target_week == 53 else target_week

    # Compute raw seasonal index for each ISO week (1-52)
    raw_idx = np.full(52, np.nan)
    for wk in range(1, 53):
        mask = iso_weeks_mapped == wk
        if mask.sum() > 0:
            raw_idx[wk - 1] = float(np.median(values[mask]) / overall_median)

    # Circular kernel smoothing with renormalization over available neighbors
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    smoothed = np.full(52, np.nan)

    for i in range(52):
        num = 0.0
        den = 0.0
        for d in range(-2, 3):
            neighbor = (i + d) % 52
            if not np.isnan(raw_idx[neighbor]):
                w = kernel[d + 2]
                num += w * raw_idx[neighbor]
                den += w
        if den > 0:
            smoothed[i] = num / den
        else:
            smoothed[i] = 1.0

    # Deseasonalize each observation
    n = len(values)
    smoothed_per_obs = np.array(
        [
            (
                smoothed[wk - 1]
                if not np.isnan(smoothed[wk - 1]) and smoothed[wk - 1] > 0
                else 1.0
            )
            for wk in iso_weeks_mapped
        ]
    )
    deseasonalized = values / smoothed_per_obs

    # Log-transform with +1 offset for safety near zero
    log_deseasonalized = np.log(deseasonalized + 1.0)

    # Time index and target position
    t = np.arange(n, dtype=float)
    t_target = (target_end - dates[0]).days / 7.0

    # Fit linear regression on log-deseasonalized values
    if n < 4:
        intercept = float(np.mean(log_deseasonalized))
        slope = 0.0
    else:
        slope, intercept = np.polyfit(t, log_deseasonalized, 1)

    # Extrapolate to target date
    log_level_at_target = intercept + slope * t_target

    # Seasonal index for target week
    idx_target = smoothed[target_week_mapped - 1]
    if np.isnan(idx_target) or idx_target <= 0:
        idx_target = 1.0

    # Compute forecast: reverse the log(+1) transform, apply seasonal index
    prediction = np.exp(log_level_at_target - 1.0) * idx_target

    return max(0.0, float(prediction))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.

Recommended response length: no more than 200 lines and approximately 12000 characters, including the code block. Keep the module docstring under 120 words. These are conciseness guidelines, not a reason to omit necessary logic or return an incomplete program. Prefer a compact implementation over a large experiment framework; return one candidate only.

Response structure example (interface only, not a modelling suggestion):
```python
"""Summarize the hypothesis, actual implementation, and any necessary deviations."""
import json
from pathlib import Path
import pandas as pd

def forecast(history, task):
    # Replace this placeholder with the complete chosen method.
    ...

history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(json.dumps({"prediction": prediction}, allow_nan=False))
```
Your actual answer must implement forecast completely, return a finite nonnegative number, and contain no ellipsis, placeholders, omitted sections, or additional code blocks. End the answer immediately after the closing Python fence.
