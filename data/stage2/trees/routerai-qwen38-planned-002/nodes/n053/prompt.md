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

sample_id: n053. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d000", "hypothesis": "The parent's fixed cap of [0.8, 1.2] suppresses the seasonal signal when the gap exceeds ~8 weeks, where the last observation sits at a very different seasonal level. Allowing the ratio to move the forecast further (up to 3x or 0.3x) for large gaps, combined with a higher alpha, will reduce MAE by letting the seasonal adjustment actually reach the correct magnitude.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute gap_weeks = (target_end - last_obs_date).days / 7.0, clamped to [0, 52]. 3. Compute the seasonal ratio exactly as in the parent: median of prior-year values at target ISO week divided by median of prior-year values at last-obs ISO week (excluding the last obs itself). 4. Set alpha and bounds as a function of gap_weeks: if gap_weeks <= 4, alpha=0.2, bounds=[0.8, 1.2]; if 4 < gap_weeks <= 12, alpha=0.4, bounds=[0.5, 2.0]; if gap_weeks > 12, alpha=0.7, bounds=[0.2, 5.0]. 5. Clamp the ratio to the chosen bounds. 6. prediction = last_obs * (1.0 + alpha * (clamped_ratio - 1.0)). 7. If fewer than 1 prior-year observation exists at either the target week or the last-obs week, fall back to persistence (prediction = last_obs). 8. Clamp prediction to max(0.0, prediction). 9. Write to working/prediction.json.", "rationale": "The parent improved only 158 MAE points over pure persistence (6333 to 6175), indicating the seasonal adjustment is too weak. The cap [0.8, 1.2] means the maximum adjustment is 20% even when the gap is 203 days (~29 weeks), which spans from the end of flu season (April, low) to the start of the next (October, rising) or into peak (January, 3-5x higher). The full seasonal ratio (n005) gave MAE 9183, showing the raw ratio is noisy, but the problem is the cap being too tight for large gaps, not the ratio concept itself. A gap-dependent relaxation should capture the seasonal shift without the noise of an uncapped ratio.", "title": "Gap-adaptive seasonal ratio with relaxed bounds for large gaps"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6174.661260511687. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Persistence with conservative capped multiplicative seasonal ratio.
Base forecast is the last observed value (persistence, MAE 6332). A small
multiplicative adjustment (alpha 0.1-0.2) is applied using the ratio of
median prior-year values in the target ISO week to median prior-year values
in the last observation's ISO week. The ratio is clamped to [0.8, 1.2],
limiting the maximum adjustment to ~4% of the base. This extracts a fraction
of the seasonal signal (full ratio gave MAE 9182) while staying anchored to
the strong persistence baseline, avoiding the overfitting of the EW trend
model (MAE 11744)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    last_obs_date = history["date"].iloc[-1]
    gap_weeks = max(0.0, min(52.0, (target_end - last_obs_date).days / 7.0))

    x = history["admissions"].values.astype(float)
    last_obs = float(x[-1])

    # ISO week numbers for all observations
    iso_weeks = history["date"].apply(lambda d: d.isocalendar().week)
    target_week = target_end.isocalendar().week
    last_week = last_obs_date.isocalendar().week

    # ref_target: all observations in the target ISO week
    mask_target = iso_weeks == target_week
    ref_target = x[mask_target.values]

    # ref_last: observations in the last obs's ISO week, excluding the last obs itself
    mask_last = iso_weeks == last_week
    ref_last = x[mask_last.values]
    if len(ref_last) > 0:
        ref_last = ref_last[:-1]

    if len(ref_last) >= 1 and len(ref_target) >= 1:
        seasonal_ref_last = float(np.median(ref_last))
        seasonal_ref_target = float(np.median(ref_target))

        if seasonal_ref_last > 0:
            ratio = seasonal_ref_target / seasonal_ref_last
            ratio = max(0.8, min(1.2, ratio))
            alpha = 0.2 if gap_weeks <= 8 else 0.1
            prediction = last_obs * (1.0 + alpha * (ratio - 1.0))
        else:
            prediction = last_obs
    else:
        prediction = last_obs

    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    return prediction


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
