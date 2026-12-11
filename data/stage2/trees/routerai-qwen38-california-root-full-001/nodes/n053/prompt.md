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

sample_id: n053. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d001", "hypothesis": "For long-lag origins, the prior-year seasonal median captures the expected November level while the last observation (from spring) reflects the current season's absolute intensity. A convex blend 0.75×seasonal + 0.25×last_obs hedges between the two signals, reducing variance when the prior-year value is an outlier relative to the current season's trajectory. Expected MAE improvement of 2-5 points over the plain seasonal median on the 7 long-lag origins.", "implementation_instructions": "Read task.json for target_end_date. Read history.csv, sort by date. Compute gap_days = (target_end_date - last_obs_date).days. If gap_days <= 28: prediction = last observation value (persistence). If gap_days > 28: (1) Compute seasonal_baseline: cand = target_end_date - 364 days; find rows with |date - cand| <= 14 days; if count >= 1, seasonal_baseline = median of those admissions; else expand to ±28 days; else use overall median. (2) last_val = last observation's admissions. (3) prediction = 0.75 * seasonal_baseline + 0.25 * last_val. (4) Clamp to max(0, prediction). Ensure finite. Write to ./working/prediction.json. Fallback: if history is empty, prediction = 0.0. If seasonal_baseline is 0 (no prior-year data), fall back to last_val alone.", "rationale": "For the long_lag fixed input, the last observation is 151 (2024-04-27) and the calendar row 2023-11-18 shows 360. The pure seasonal median (~360-460) may overestimate if the 2024-25 season is weaker than 2023-24, while pure persistence (151) underestimates the November peak. A 75/25 blend (~300-360) provides a more robust central estimate.", "title": "Seasonal-persistence convex blend for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-03-30"], "expected": "prediction equals 0.75 * seasonal_baseline + 0.25 * 151 (the last observation on 2024-04-27); with seasonal_baseline derived from rows near 2023-11-19, the output should fall between 151 and the seasonal median, specifically in the range ~250-360"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 522.5153744131997. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped seasonal ratio scaling for long-lag origins in weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: use persistence (last observation's admissions value)
- If gap_days > 28:
  1. Compute seasonal baseline: cand = target_end_date - 364 days.
     Find all history rows with |date - cand| <= 14 days.
     - If count >= 1: seasonal_baseline = median of those admissions
     - If count == 0: fall back to median within 28 days of cand, then overall median
  2. Compute recent_median = median of last min(8, len(df)) admissions
  3. Compute prior_season_date = last_obs_date - 364 days.
     Find prior_season_median = median of rows within ±21 days of prior_season_date.
     If no rows found, prior_season_median = 0.
  4. If prior_season_median > 0:
       ratio = recent_median / prior_season_median
       ratio = clamp(ratio, 0.5, 3.0)
       scale = ratio ** 0.3
       prediction = seasonal_baseline * scale
     Else:
       prediction = seasonal_baseline
  5. Clamp to max(0, prediction). Ensure finite.

Rationale: When the gap is large, the prior-year same-week value may be biased if the
current season intensity differs from last year. Scaling by a damped ratio of recent
activity to the prior-year same-season activity (raised to power 0.3 for damping)
adjusts for intensity shifts while remaining conservative.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Persistence: use last observation
            prediction = last_obs_val
        else:
            # Step 1: Compute seasonal baseline
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)
            candidates = df[mask_14]

            if len(candidates) >= 1:
                seasonal_baseline = float(candidates["admissions"].median())
            else:
                # Fallback 1: median of rows within 28 days of cand
                mask_28 = (df["date"] - cand).abs() <= pd.Timedelta(days=28)
                if mask_28.any():
                    seasonal_baseline = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Fallback 2: overall median
                    seasonal_baseline = float(df["admissions"].median())

            # Step 2: Compute recent_median
            n_recent = min(8, len(df))
            recent_median = float(df["admissions"].iloc[-n_recent:].median())

            # Step 3: Compute prior_season_median
            prior_season_date = last_obs_date - pd.Timedelta(days=364)
            diff_ps = (df["date"] - prior_season_date).abs()
            mask_ps = diff_ps <= pd.Timedelta(days=21)
            ps_candidates = df[mask_ps]

            if len(ps_candidates) >= 1:
                prior_season_median = float(ps_candidates["admissions"].median())
            else:
                prior_season_median = 0.0

            # Step 4: Apply damped ratio scaling
            if prior_season_median > 0:
                ratio = recent_median / prior_season_median
                ratio = min(max(ratio, 0.5), 3.0)
                scale = ratio**0.3
                prediction = seasonal_baseline * scale
            else:
                prediction = seasonal_baseline

            # Step 5: Clamp
            prediction = max(0.0, prediction)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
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
