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

sample_id: n011. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d000", "hypothesis": "Anchoring to the last observation (persistence) and applying only a small damped seasonal adjustment (20% of the seasonal deviation) will beat the parent because the parent's pure seasonal component for large gaps introduces noise that outweighs its signal, while persistence alone (MAE 6332) already captures the dominant level information.", "implementation_instructions": "1. Load history.csv and task.json as in the parent. 2. Compute target_end_date and its ISO week. 3. Set base = last observation (history['admissions'].iloc[-1]). 4. Compute ISO year and week for all history rows. 5. For each ISO year present, compute the annual mean of admissions. 6. Compute seasonal_ratio for each row as admissions / annual_mean (guard against zero). 7. Collect all seasonal_ratios where hist_iso_week == target_iso_week. 8. If matches exist, compute robust_ratio = median of those ratios. If no exact match, use the circular-nearest week's ratio. 9. Apply damped adjustment: forecast = base * (1.0 + 0.2 * (robust_ratio - 1.0)). 10. Clip to max(0, forecast). 11. Write to prediction.json. This ensures the forecast is always within 20% of the last observation's multiplicative seasonal deviation, avoiding the large errors from pure seasonal projection.", "rationale": "The persistence baseline n000 achieves MAE 6332, substantially better than the parent n005 at 9182. The parent uses pure seasonal forecast (level * ratio) for gaps > 28 days, which is the regime where it most deviates from persistence. The seasonal ratio is computed from a single most-recent-year match, making it noisy. A damped nudge preserves the strong persistence signal while allowing a gentle seasonal correction when the ratio is informative.", "title": "Damped seasonal nudge anchored to last observation"}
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
