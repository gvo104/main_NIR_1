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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "Separating the current epidemic level from the seasonal shape via a multiplicative ratio will reduce MAE because it adapts to the current year's intensity while still projecting to the correct point in the seasonal cycle, unlike the parent's additive average of same-week values which conflates level shifts with seasonal position.", "implementation_instructions": "1. Load history.csv and task.json as in the parent. Parse target_end_date from task.json. 2. Compute the gap in days between the last observation date and target_end_date. 3. Estimate current level: take the mean of the last min(8, len(history)) observations. Call this 'level'. 4. For each distinct ISO year present in the history, compute the mean admissions for that year (year_mean). 5. For each observation, compute seasonal_ratio = admissions / year_mean for its ISO year. 6. Identify the target ISO week (year, week) from target_end_date. 7. Find all observations whose ISO week number matches the target ISO week number. For each, record its seasonal_ratio and its ISO year. 8. Select the seasonal_ratio from the most recent ISO year that has a match. If multiple observations share that ISO year and week (should not happen with weekly data), average them. 9. If no same-week observation exists in any year, find the observation whose ISO week number is closest to the target (circular distance mod 52) and use its seasonal_ratio. 10. Compute forecast = level * selected_seasonal_ratio. 11. If gap <= 14 days, blend: forecast = 0.7 * last_observation + 0.3 * (level * seasonal_ratio). This ensures persistence dominates when the target is imminent. 12. Clamp to max(0, forecast). Write to working/prediction.json.", "rationale": "The parent (MAE 11372) is worse than the persistence baseline (MAE 6332), indicating that averaging same-ISO-week values across years is harmful. With only 83-138 rows (1.6-2.6 years), each ISO week has at most 2-3 observations. When the epidemic level differs substantially between years, the simple weighted average of raw values is biased. A multiplicative seasonal ratio (value / annual mean) isolates the seasonal shape and is more robust to level shifts. The persistence baseline succeeds because the recent level is informative; this direction preserves that signal while adding seasonal projection for the gap.", "title": "Multiplicative seasonal ratio applied to adaptive recent level"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 11372.116308310204. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Weighted multi-year seasonal average by ISO week for influenza hospitalization forecasting.
Matches all historical observations in the same ISO week as target_end_date, applies
exponential recency decay (rate 0.5), and returns the weighted mean. Falls back to
nearest 52-week observation if no same-week matches exist. This captures the seasonal
pattern while smoothing year-to-year noise, improving over the persistence baseline."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_year, target_iso_week, _ = target_end.isocalendar()

    # Compute ISO year and week for each history row
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int)
    hist_iso_week = iso["week"].astype(int)

    # Filter to observations in the same ISO week number
    mask = hist_iso_week == target_iso_week
    same_week = history[mask].copy()
    same_week["iso_year"] = hist_iso_year[mask].values

    if len(same_week) == 0:
        # Fallback: nearest observation to 52 weeks before target_end_date
        target_52 = target_end - pd.Timedelta(weeks=52)
        diffs = (history["date"] - target_52).abs()
        idx = diffs.idxmin()
        return max(0.0, float(history.loc[idx, "admissions"]))

    # Exponential recency weighting
    years_ago = target_iso_year - same_week["iso_year"]
    weights = np.exp(-0.5 * years_ago.values)

    # Weighted average, clamped to nonnegative
    prediction = np.average(same_week["admissions"].values, weights=weights)
    return max(0.0, float(prediction))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    # Ensure finite and nonnegative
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
