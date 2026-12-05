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

sample_id: n012. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "Estimating a current level via exponential weighting (half-life 4 weeks) and projecting a damped short-term trend to the target date will outperform the parent by capturing recent directional movement (e.g., post-peak decline) without the instability of seasonal ratios, and by naturally reverting to the level over large gaps via trend damping.", "implementation_instructions": "1. Load history.csv and task.json. 2. Parse dates and admissions as float array. 3. Compute gap_weeks = (target_end_date - last_obs_date).days / 7.0, clipped to [0, 52]. 4. Estimate level: apply exponential weights w_i = 0.5^((n-1-i)/4) for i=0..n-1 (most recent gets weight 1), then level = sum(w_i * x_i) / sum(w_i). 5. Estimate trend: if n >= 5, compute the slope of admissions over the last min(8, n) observations via np.polyfit(range(m), x[-m:], 1)[0] where m = min(8, n). This gives a per-week slope. 6. Damp the trend: effective_trend = trend * (0.7 ** gap_weeks). 7. Forecast = level + effective_trend * gap_weeks. 8. If gap_weeks < 1, blend: forecast = 0.7 * last_obs + 0.3 * (level + effective_trend * gap_weeks). 9. Clip to max(0.0, forecast). 10. Write to prediction.json. This approach uses only recent data for level (robust to stale history), captures direction via trend, and damps the trend to prevent over-extrapolation over large publication gaps.", "rationale": "The parent's level estimate (mean of last 8) is unweighted and its seasonal ratio is from a single year, both of which are noisy. The persistence baseline (MAE 6332) shows the current level is the strongest signal. A damped trend adds a small directional correction: if admissions are declining post-peak, the forecast adjusts downward; if flat (off-season), the trend is near zero and the forecast equals the level. Trend damping (0.7^gap_weeks) prevents runaway extrapolation over the up-to-29-week gaps observed in the data.", "title": "Exponentially weighted level with damped short-term trend"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9182.586753028163. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Multiplicative seasonal ratio applied to adaptive recent level for influenza forecasting.
Separates epidemic level from seasonal shape by computing value/year_mean ratios per ISO year,
then projects the current level forward using the seasonal ratio for the target ISO week.
Blends with persistence when the target is near the last observation. Deviation from direction:
adds a smooth intermediate blend for gaps 15-28 days to avoid a discontinuity."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_year, target_iso_week, _ = target_end.isocalendar()
    target_iso_week = int(target_iso_week)
    target_iso_year = int(target_iso_year)

    # Compute gap in days
    last_obs_date = history["date"].iloc[-1]
    gap = (target_end - last_obs_date).days

    # Estimate current level: mean of last min(8, len) observations
    n_level = min(8, len(history))
    level = history["admissions"].iloc[-n_level:].mean()

    # Compute ISO year and week for each history row
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int).values
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    # For each ISO year, compute year_mean
    year_means = {}
    for y in np.unique(hist_iso_year):
        mask = hist_iso_year == y
        year_means[int(y)] = admissions[mask].mean()

    # Compute seasonal_ratio for each observation
    seasonal_ratios = np.ones(len(history))
    for i in range(len(history)):
        ym = year_means.get(int(hist_iso_year[i]), 0.0)
        if ym > 1.0:
            seasonal_ratios[i] = admissions[i] / ym

    # Find observations matching target ISO week number
    same_week_mask = hist_iso_week == target_iso_week
    same_week_indices = np.where(same_week_mask)[0]

    if len(same_week_indices) > 0:
        # Select from most recent ISO year that has a match
        candidate_years = hist_iso_year[same_week_indices]
        most_recent_year = int(candidate_years.max())
        recent_mask = same_week_mask & (hist_iso_year == most_recent_year)
        recent_indices = np.where(recent_mask)[0]
        selected_ratio = float(seasonal_ratios[recent_indices].mean())
    else:
        # Fallback: closest ISO week by circular distance mod 52
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(circular.argmin())
        selected_ratio = float(seasonal_ratios[closest_idx])

    # Seasonal forecast
    seasonal_forecast = level * selected_ratio

    # Blend with persistence based on gap
    last_obs = float(history["admissions"].iloc[-1])
    if gap <= 7:
        w_persist = 0.7
    elif gap <= 14:
        w_persist = 0.5
    elif gap <= 28:
        w_persist = 0.3
    else:
        w_persist = 0.0

    if w_persist > 0.0:
        prediction = w_persist * last_obs + (1.0 - w_persist) * seasonal_forecast
    else:
        prediction = seasonal_forecast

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
