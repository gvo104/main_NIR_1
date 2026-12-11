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

sample_id: n057. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d001", "hypothesis": "When the seasonal ratio is extreme (prior_recent_val small relative to prior_target_val), the ratio-scaled prediction overshoots. Blending 70% ratio-scaled with 30% prior-year target window mean provides a stabilizing anchor at the prior-year absolute level, reducing over-prediction on short-lag origins where the season ramps up sharply.", "implementation_instructions": "1. Read history.csv and task.json as in parent. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 28 (short-lag): a. target_cand = target_end_date - 364 days. b. prior_target_val = find_nearest_obs(df, target_cand). c. recent_cand = last_obs_date - 364 days. d. prior_recent_val = find_nearest_obs(df, recent_cand). e. If prior_recent_val > 0: ratio = prior_target_val / prior_recent_val; pred_ratio = last_obs * ratio. Else: pred_ratio = last_obs. f. Compute pred_prior: mean of all observations within ±14 days of target_cand. If no obs in ±14d, use ±28d. If still none, pred_prior = prior_target_val. g. prediction = 0.7 * pred_ratio + 0.3 * pred_prior. 4. If gap_days > 28 (long-lag): use parent's window-mean logic unchanged. 5. Clamp to [0, inf). Write to ./working/prediction.json. Fallback: empty df → 0.", "rationale": "The parent's pure multiplicative approach (last_obs * ratio) has no absolute-level constraint. On the short_lag case, ratio=459/231≈1.99 is moderate, but on other origins where prior_recent_val is very small the ratio can exceed 3-5, producing implausibly high forecasts. The prior-year window mean (already computed in the long-lag branch) provides a natural anchor at the expected seasonal level.", "title": "Blend ratio-scaled with prior-year window mean", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "pred_ratio = 142*(459/231)≈282; pred_prior = mean of obs within ±14d of 2023-11-23 (window includes 2023-11-25=459 and 2023-11-11=231); final prediction = 0.7*282 + 0.3*pred_prior, which lies between min(282,pred_prior) and max(282,pred_prior)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 471.8431384328647. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio scaling for short-lag origins.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28 (short-lag):
   a. target_cand = target_end_date - 364 days
   b. Find observation in history nearest to target_cand → prior_target_val
   c. recent_cand = last_obs_date - 364 days
   d. Find observation nearest to recent_cand → prior_recent_val
   e. If prior_recent_val > 0: ratio = prior_target_val / prior_recent_val
      prediction = last_obs * ratio
   f. Fallback (prior_recent_val == 0): prediction = last_obs (persistence)
4. If gap_days > 28 (long-lag):
   a. Use ±14-day prior-year window mean around target_end_date - 364
   b. Fallback: ±28-day window mean
   c. Fallback: overall median
   d. Fallback for empty history: 0
5. Clamp to [0, inf). Write to ./working/prediction.json.

Applicability:
- Short-lag origins: The ratio captures intra-seasonal trajectory (ramp-up or
  decay) that persistence misses. When the season is growing or declining,
  scaling the last observation by the prior-year ratio projects the expected
  level at the target date.
- Long-lag origins: Recent data is stale; rely on prior-year seasonal signal
  via window mean.

Check trace:
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09, gap = 14 days
- target_cand = 2023-11-24, nearest obs = 2023-11-25 (459)
- recent_cand = 2023-11-09, nearest obs = 2023-11-11 (231)
- ratio = 459/231 ≈ 1.987, prediction = 142 * 1.987 ≈ 282.1
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date):
    """Find the admission value in df nearest to target_date by absolute date difference."""
    diff = (df["date"] - target_date).abs()
    idx = diff.idxmin()
    return float(df.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: seasonal ratio scaling
            target_cand = target_end_date - pd.Timedelta(days=364)
            recent_cand = last_obs_date - pd.Timedelta(days=364)

            prior_target_val = find_nearest_obs(df, target_cand)
            prior_recent_val = find_nearest_obs(df, recent_cand)

            if prior_recent_val > 0:
                ratio = prior_target_val / prior_recent_val
                prediction = last_obs * ratio
            else:
                prediction = last_obs
        else:
            # Long-lag: prior-year window mean
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
