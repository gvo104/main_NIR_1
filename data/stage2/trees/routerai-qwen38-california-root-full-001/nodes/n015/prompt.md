# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n015. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d001", "hypothesis": "The parent's ratio concept (scale prior-year target by current/prior intensity) is sound but its 3-week individual ratio is too noisy. Using a 12-week median for both numerator and denominator reduces variance by a factor of roughly sqrt(12) per side, yielding a stable intensity ratio. Expected effect: captures the true seasonal intensity shift (current season is clearly milder than prior year in the short_lag case: recent values 30-142 vs prior-year 459) without the per-week noise that hurt the parent.", "implementation_instructions": "Read task.json and history.csv as before. Compute lag_days. If lag_days <= 28: (1) prior_year_target = target_end_date - 364 days; find nearest observation within 14 days; if not found, fall back to persistence (last value). (2) Build a 12-week window ending at the last observed date: take up to 12 most recent observations. (3) For each observation in that window, compute its prior-year date (364 days earlier) and find the nearest observation within 14 days in history. (4) Collect all (current_value, prior_value) pairs where prior_value > 0. (5) If at least 4 valid pairs exist: ratio = median(current_values) / median(prior_values); clamp ratio to [0.1, 5.0]; prediction = prior_year_target_value * ratio. (6) If fewer than 4 valid pairs: fall back to persistence (last observed value). If lag_days > 28: same as parent (prior-year same-week within 7 days, else median). Fallback for empty history: prediction = 0. Clamp final to [0, inf].", "rationale": "In the short_lag case, recent admissions (30, 30, 70, 130, 89, 142) are far below the prior-year target-week value of 459, indicating a milder season. The parent's 3-ratio median cannot reliably estimate this ~0.3 intensity ratio from individual weeks. A 12-week median ratio would be more stable and better calibrated.", "title": "Aggregate seasonal ratio with 12-week window", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-05", "2023-11-25"], "expected": "Lag is 14 days, entering the short-lag aggregate ratio branch. The prior-year target (2023-11-25) has value 459. The 12-week window of current observations (ending 2024-11-09) will be compared to their 364-day-prior counterparts. Given current values are well below prior-year levels, the ratio will be < 1.0, producing a prediction substantially below 459 but above 0, in the range [50, 300]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 584.6957723266213. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio scaling for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  Compute a seasonal intensity ratio by comparing recent observations to their
  prior-year counterparts (364 days earlier). The ratio scales the prior-year
  target-week value to produce the forecast. Multiple recent reference points
  are used (up to 3) and the median ratio is taken for robustness. The ratio
  is clamped to [0.2, 5.0] to prevent extreme predictions from noisy references.
- For long-lag origins (>28 days): use the nearest prior-year same-week
  observation (within 7 days); if unavailable, use the overall median.
- Fallback to persistence (last observed value) when the ratio mechanism
  cannot be applied (missing references, zero denominators).

Applicability: Best when the influenza season has a recognizable shape
(rising, peak, or declining) and the current season's intensity relative to
the prior year is a stable ratio. This captures seasonal trajectory that
pure persistence ignores.

Deviation from instructions: Uses median of up to 3 recent reference ratios
instead of a single ratio for robustness against noisy individual observations.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=14):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[min_diff_pos]), True
    return None, False


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Seasonal ratio scaling
            # Find prior-year target
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            target_prior, found_target = find_nearest_obs(
                df, prior_year_target, max_days=14
            )

            if found_target and target_prior is not None:
                # Compute ratios from up to 3 most recent observations
                ratios = []
                for i in range(min(3, n)):
                    obs_date = df["date"].iloc[-1 - i]
                    obs_val = float(df["admissions"].iloc[-1 - i])

                    prior_ref = obs_date - pd.Timedelta(days=364)
                    ref_prior, found_ref = find_nearest_obs(df, prior_ref, max_days=14)

                    if found_ref and ref_prior is not None and ref_prior > 0:
                        ratios.append(obs_val / ref_prior)

                if ratios:
                    ratio = float(np.median(ratios))
                    # Clamp ratio to prevent extreme predictions
                    ratio = max(0.2, min(5.0, ratio))
                    prediction = target_prior * ratio
                else:
                    # No valid ratios, fall back to persistence
                    prediction = last_value
            else:
                # Prior-year target not found, fall back to persistence
                prediction = last_value
        else:
            # Long lag: use prior-year same-week
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)

            if found and prior_val is not None:
                prediction = prior_val
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
