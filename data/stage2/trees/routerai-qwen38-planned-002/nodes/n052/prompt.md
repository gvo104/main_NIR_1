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

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d001", "hypothesis": "Replacing the last observation with a 4-week median (robust to single-week noise) and using a faster gap decay (reaching 50% seasonal weight by week 8 instead of week 11) will reduce MAE by providing a more stable level estimate and more quickly acknowledging that stale observations are in a different epidemiological context.", "implementation_instructions": "1. Load history.csv and task.json as in the parent.\n2. Compute target_end from task.json and last_obs_date from the last row.\n3. Compute gap_weeks = max(0, min(52, (target_end - last_obs_date).days / 7)).\n4. Compute robust_level = median of the last min(4, n) admissions values.\n5. Compute seasonal reference: find all observations within 35 days of (target_end - 364 days). If at least 2 exist, seasonal_ref = their median. Otherwise, seasonal_ref = median of the last min(52, n) observations.\n6. Compute the blend weight w with faster decay: w=1.0 if gap_weeks<=2; w=0.3 if gap_weeks>=14; otherwise w = 1.0 - 0.7*(gap_weeks-2.0)/12.0.\n7. prediction = w * robust_level + (1-w) * seasonal_ref, clamped to >= 0.\n8. Write prediction to working/prediction.json as {\"prediction\": value}.", "rationale": "Influenza admissions have high week-to-week variability. The parent uses the single last observation as the persistence component, which is a noisy estimate of the current level. A 4-week median is more stable while still reflecting recent conditions. Additionally, the parent's linear gap function keeps 70% weight on the last observation even at a 10-week gap, which is likely in a very different epidemiological context (e.g., peak vs. off-season). A faster decay (reaching 0.3 weight by week 14 instead of week 20) more aggressively shifts to the seasonal reference when the observation is stale, reducing the influence of an outdated signal.", "title": "Robust 4-week median level with faster gap decay"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6260.0. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Gap-adaptive blend of persistence and seasonal reference for influenza forecasting.
For small publication gaps (≤2 weeks), uses pure persistence (last observation).
For large gaps, blends toward a seasonally-aware reference: the median of observations
from approximately the same calendar period one year before the target date. Falls back
to the 52-week median if no same-season observations exist. The blend weight decreases
linearly with gap size, clamped at 0.3 for gaps ≥20 weeks. This avoids the trend
extrapolation instability that hurt the parent (MAE 11744 vs persistence MAE 6332)."""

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
    dates = history["date"]
    last_obs = float(x[-1])

    # Robust typical level: median of last 52 observations
    recent_median = float(np.median(x[-min(52, n) :]))

    # Seasonal reference: observations near the same calendar period last year
    target_last_year = target_end - pd.Timedelta(days=364)
    date_diffs = (dates - target_last_year).dt.days.abs()
    seasonal_mask = (date_diffs <= 21).values
    if int(np.sum(seasonal_mask)) >= 2:
        seasonal_ref = float(np.median(x[seasonal_mask]))
    else:
        seasonal_ref = recent_median

    # Gap-dependent blend weight on last observation
    if gap_weeks <= 2.0:
        w = 1.0
    elif gap_weeks >= 20.0:
        w = 0.3
    else:
        w = 1.0 - 0.7 * (gap_weeks - 2.0) / 18.0

    prediction = w * last_obs + (1.0 - w) * seasonal_ref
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
