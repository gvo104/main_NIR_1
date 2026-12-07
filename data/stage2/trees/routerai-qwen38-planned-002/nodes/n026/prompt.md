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

sample_id: n026. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d001", "hypothesis": "The seasonal ratio approach (n005, MAE 9182) captures real seasonal structure but is too aggressive with limited data. Applying the ratio as a small capped multiplicative adjustment (max 20%) to the persistence forecast extracts a fraction of the seasonal signal while remaining anchored to the proven persistence baseline, reducing MAE below pure persistence.", "implementation_instructions": "1. Read input/history.csv with parse_dates on date column; read input/task.json for target_end_date. 2. Compute gap_weeks = (target_end_date - last_obs_date).days / 7.0, clamped to [0, 52]. 3. Extract admissions array x; compute last_obs = x[-1]. 4. Compute ISO week numbers for all dates using .isocalendar().week. 5. Let target_week = ISO week of target_end_date; let last_week = ISO week of last_obs_date. 6. ref_last = admissions values where ISO week == last_week, excluding the last observation itself. ref_target = admissions values where ISO week == target_week. 7. If len(ref_last) >= 1 and len(ref_target) >= 1: compute seasonal_ref_last = np.median(ref_last), seasonal_ref_target = np.median(ref_target). Compute ratio = seasonal_ref_target / seasonal_ref_last. Clamp ratio to [0.8, 1.2]. Set alpha = 0.2 if gap_weeks <= 8 else 0.1. prediction = last_obs * (1.0 + alpha * (ratio - 1.0)). 8. Else: prediction = last_obs (fallback to pure persistence). 9. Clamp: prediction = max(0.0, prediction). 10. Verify prediction is finite; if not, set to 0.0. 11. Write {\"prediction\": prediction} to working/prediction.json.", "rationale": "n005 achieved MAE 9182, the second-best result, confirming the seasonal ratio contains useful signal. However, it is still worse than persistence (6332), indicating the ratio is noisy with only 1-3 prior-year observations per ISO week. By scaling the adjustment to 10-20% of the seasonal effect and capping the ratio to [0.8, 1.2], we extract a small amount of directional seasonal information without the variance that made n005 worse than persistence. The multiplicative form preserves the scale of the persistence forecast and the cap prevents extreme adjustments.", "title": "Persistence with conservative capped multiplicative seasonal ratio"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 11743.917858149478. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Exponentially weighted level with damped short-term trend for influenza forecasting.
Estimates current level via exponential weighting (half-life 4 weeks), captures recent
directional movement via linear trend over the last 8 observations, and damps the trend
exponentially (0.7^gap_weeks) to prevent over-extrapolation over large publication gaps.
Blends with last observation for small gaps (<1 week). Avoids the seasonal ratio
instability that hurt the parent (MAE 9182 vs persistence 6332)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    last_obs_date = history["date"].iloc[-1]
    gap_weeks = max(0.0, min(52.0, (target_end - last_obs_date).days / 7.0))

    x = history["admissions"].values.astype(float)
    n = len(x)

    # Exponentially weighted level (half-life 4 weeks)
    idx = np.arange(n)
    weights = 0.5 ** ((n - 1 - idx) / 4.0)
    level = float(np.sum(weights * x) / np.sum(weights))

    # Short-term trend: slope over last min(8, n) observations
    if n >= 5:
        m = min(8, n)
        slope = float(np.polyfit(np.arange(m), x[-m:], 1)[0])
    else:
        slope = 0.0

    # Damp the trend to prevent runaway extrapolation over large gaps
    effective_trend = slope * (0.7**gap_weeks)

    # Base forecast: level projected forward with damped trend
    base_forecast = level + effective_trend * gap_weeks

    # Blend with last observation for very small gaps
    last_obs = float(x[-1])
    if gap_weeks < 1.0:
        prediction = 0.7 * last_obs + 0.3 * base_forecast
    else:
        prediction = base_forecast

    return max(0.0, float(prediction))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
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
