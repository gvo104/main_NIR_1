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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d001", "hypothesis": "Fitting a linear trend to log-deseasonalized values and extrapolating to the target date will capture systematic drift in the underlying admission level, improving forecasts especially at origins with large gaps where the level may have shifted relative to the last observation.", "implementation_instructions": "1. Keep the parent's circular-kernel smoothed seasonal index computation unchanged.\n2. Deseasonalize every observation: deseasonalized[i] = values[i] / smoothed_idx[week_i]. If smoothed_idx[week_i] is zero or NaN, use 1.0.\n3. Compute log_deseasonalized = np.log(deseasonalized + 1.0) to handle any near-zero values safely.\n4. Create a time index t = np.arange(n) where n is the number of observations. Compute t_target as the number of weeks from the first observation to target_end_date: t_target = (target_end - dates[0]).days / 7.0.\n5. Fit a simple linear regression using numpy: slope, intercept = np.polyfit(t, log_deseasonalized, 1). If n < 4, skip the trend and use the mean of log_deseasonalized as the level (intercept = mean, slope = 0).\n6. Compute log_level_at_target = intercept + slope * t_target.\n7. Compute the forecast: prediction = np.exp(log_level_at_target - 1.0) * smoothed_idx[target_week]. The -1.0 inside exp accounts for the +1.0 added in step 3.\n8. If smoothed_idx[target_week] is NaN, use 1.0.\n9. Clamp the result to a minimum of 0.0.\n10. Write the prediction to ./working/prediction.json as before.\n\nKey difference from parent: the parent uses a static level (last observation deseasonalized). This direction models the level as a linear function of time and extrapolates, which is advantageous when there is drift in the underlying admission rate over the observation window.", "rationale": "The parent assumes a constant level (implicitly using the last observation's deseasonalized value as the entire level). If admissions exhibit a gradual upward or downward trend over the observation window, this assumption is violated and the error grows with the gap between the last observation and the target. A two-parameter linear fit on 83-138 log-deseasonalized points is well within the data budget and adds minimal variance while capturing any systematic drift. This is a fundamentally different mechanism from the parent: it models how the level changes over time rather than estimating a static level.", "title": "Log-linear trend extrapolation on deseasonalized data"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6356.565575579101. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Circular-kernel smoothed seasonal indices for multiplicative adjustment.
Reduces variance in per-week seasonal ratio estimates by pooling information
from adjacent ISO weeks via a 5-point circular kernel [0.1,0.2,0.4,0.2,0.1].
With only 1-3 observations per ISO week, raw medians are high-variance; the
smoothed ratio of target-week index to last-week index provides a more stable
seasonal correction than the parent's unsmoothed approach."""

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
    last_week = int(iso_weeks[-1])
    last_week_mapped = 1 if last_week == 53 else last_week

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

    # Retrieve smoothed indices for target and last-observed weeks
    idx_target = smoothed[target_week_mapped - 1]
    idx_last = smoothed[last_week_mapped - 1]

    if np.isnan(idx_target):
        idx_target = 1.0
    if np.isnan(idx_last) or idx_last <= 0:
        idx_last = 1.0

    # Multiplicative adjustment, clamped to [0.3, 3.0]
    adjustment = idx_target / idx_last
    adjustment = float(np.clip(adjustment, 0.3, 3.0))

    prediction = float(values[-1]) * adjustment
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
