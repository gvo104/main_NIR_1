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

sample_id: n038. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d001", "hypothesis": "Using the observation nearest to the target's time-of-year as a seasonal base, then scaling by the ratio of recent 8-week mean activity to the same 8-week window one year earlier, will capture both seasonality and inter-season intensity changes that the parent's static ratio approach misses.", "implementation_instructions": "1. Read input/history.csv and input/task.json. Parse dates, values, target_end_date.\n2. persistence = float(values[-1]).\n3. Compute target_doy = target_end_date.dayofyear.\n4. For each observation, compute its day-of-year. Find the observation whose dayofyear is closest to target_doy (circular distance mod 365). Call this obs_nn with value v_nn and date d_nn.\n5. If no observation has dayofyear within 60 days of target_doy (circular), set prediction = persistence and skip to step 9.\n6. Compute intensity ratio: Let recent_window = observations in the 8 weeks (56 days) ending at the last available date. Let recent_mean = mean of their values. Let prior_window = observations in the 8 weeks ending at (d_nn - 364 days) if such dates exist in the data. If prior_window has at least 2 observations: prior_mean = mean of prior_window values; intensity_ratio = recent_mean / max(prior_mean, 1.0). Otherwise: intensity_ratio = 1.0.\n7. Clamp intensity_ratio to [0.3, 3.0] to avoid extreme scaling.\n8. prediction = v_nn * intensity_ratio.\n9. Clamp: prediction = max(0.0, prediction). If not finite, set prediction = persistence.\n10. Write {\"prediction\": prediction} to working/prediction.json.", "rationale": "n001 (52-week lag, MAE 9299) fails because it assumes constant flu intensity year-over-year. The parent (MAE 18760) fails because its ratio-to-cumulative-level indices are noisy with few per-week observations. An intensity ratio (recent mean / same-period-last-year mean) explicitly accounts for the fact that 2023-24 was a severe season while 2022-23 was milder, as visible in the released data (April 2024 values 2337-3957 vs. October 2022 values 891-1618). This mechanism is distinct from the parent: it uses raw same-season values directly rather than ratios to a global level.", "title": "Nearest same-season observation scaled by year-over-year intensity ratio"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 18760.4085190461. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Median-based seasonal indices with recency-weighted level for influenza
hospital admission forecasting. Computes per-ISO-week medians of
observation-to-cumulative-level ratios, then applies the target week's index
to a recency-weighted level estimate. Avoids the 52-parameter estimation
problem of ETS on short or gappy histories. Deviation from parent: replaces
the failed ETS import with the planner's seasonal-index method, which is
robust to outliers and requires no state-space convergence."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0

    if n < 10:
        return max(0.0, float(values[-1]))

    # Extract ISO week-of-year for each observation
    iso_weeks = np.array([d.isocalendar()[1] for d in dates])

    # Compute recency-weighted level for the full series
    # w_i = decay^(n-1-i): most recent gets weight 1, older get less
    decay = 0.98
    weights = decay ** np.arange(n - 1, -1, -1)
    level = float(np.sum(weights * values) / np.sum(weights))

    # Compute cumulative levels recursively:
    # level_i = sum_{j=0}^{i} decay^(i-j) * x_j / sum_{j=0}^{i} decay^(i-j)
    levels = np.zeros(n)
    cum_wsum = 0.0
    cum_w = 0.0
    for i in range(n):
        cum_wsum = decay * cum_wsum + values[i]
        cum_w = decay * cum_w + 1.0
        levels[i] = cum_wsum / cum_w

    # Compute ratio x_i / level_i for each observation
    ratios = np.ones(n)
    mask_pos = levels > 0
    ratios[mask_pos] = values[mask_pos] / levels[mask_pos]

    # For each ISO week, compute median of ratios (require >= 2 obs)
    unique_weeks = np.unique(iso_weeks)
    week_indices = {}
    for w in unique_weeks:
        wm = iso_weeks == w
        wr = ratios[wm]
        if len(wr) >= 2:
            week_indices[int(w)] = float(np.median(wr))
        else:
            week_indices[int(w)] = 1.0

    # Target and last-observed ISO weeks
    target_week = int(target_end.isocalendar()[1])
    last_week = int(iso_weeks[-1])

    target_index = week_indices.get(target_week, 1.0)
    last_index = week_indices.get(last_week, 1.0)

    # Seasonal adjustment ratio
    if last_index > 0:
        ratio = target_index / last_index
    else:
        ratio = 1.0

    prediction = level * ratio
    prediction = max(0.0, float(prediction))

    # Ensure finite
    if not np.isfinite(prediction):
        prediction = max(0.0, float(values[-1]))

    return prediction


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
