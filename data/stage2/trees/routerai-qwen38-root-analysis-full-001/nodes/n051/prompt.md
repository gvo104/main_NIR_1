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

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "For long-lag origins (161-203 days ahead), the current season's phase (e.g., descending spring tail) differs from the target's phase (e.g., winter peak). The median YoY ratio from the current phase overstates the target season's intensity. Tightening the ratio clip from [0.5, 2.0] to [0.8, 1.3] when the last observation's value is below 50% of the target's annual analogue should reduce overprediction on the 7 long-lag origins.", "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days. If target_lag_days <= 14: unchanged from parent (seasonal-bridge ratio with multiplicative scaling, clip [0.5, 2.0]). If target_lag_days > 14 (long-lag): if n_rows >= 55: find A = admissions at nearest row to (target_end_date - 364d). Compute median R of YoY ratios for last 4 observations (each obs / its nearest 364d analogue, only where analogue > 0). Determine phase mismatch: if last_obs_value < 0.5 * A, use tight clip [0.8, 1.3]; otherwise use standard clip [0.5, 2.0]. Apply: prediction = A * clip(R, clip_low, clip_high). If len(ratios) < 2: prediction = A. If n_rows < 55: prediction = median of all admissions. Fallbacks: n_rows=0 gives 0.0; n_rows=1 gives that value; if no valid ratios, use A directly. Required inputs: history.csv, task.json. No external data.", "rationale": "In the long_lag fixed input, the last observation is 2337 (2024-04-27, descending spring tail) and the target's annual analogue is 3422 (2023-11-18, winter peak). The last 4 observations (5911, 5445, 4951, 3957) have very high YoY ratios because the 2024 spring season was anomalously intense relative to 2023 spring. The median ratio would be well above 2.0, clipped to 2.0, giving prediction = 3422*2.0 = 6844. However, an anomalously intense spring does not imply an equally intense winter; the ratio between seasons is not the same as the ratio within a season. A tighter clip of [0.8, 1.3] would give 3422*1.3 = 4449, which is more conservative and likely closer to the true winter peak.", "title": "Phase-aware ratio clip for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Branch: last_obs=2337 < 0.5*3422=1711 is FALSE (2337 > 1711), so standard clip [0.5, 2.0] applies. A=3422 (2023-11-18). Median R from last 4 ratios is high (>2), clipped to 2.0, prediction = 3422*2.0 = 6844."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4975.158813929846. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-lag seasonal-bridge ratio for one-week-ahead influenza forecasting.

Mechanism:
- Short-lag regime (target_lag_days <= 14):
  Instead of simple persistence, scale the last observation by a year-over-year
  seasonal ratio. Find the nearest observation to (target_end_date - 364 days)
  as A and to (last_observed_date - 364 days) as B, each within 7 days tolerance.
  If both exist and B > 0, compute r = A/B clipped to [0.5, 2.0], and
  prediction = base * r. This captures the seasonal slope over the two-week gap.
  If only A exists, use A (if positive) else base. If neither exists, use base.
- Long-lag regime (target_lag_days > 14): Unchanged from parent - seasonal-ratio
  adjusted annual analogue using median of last 4 observations' YoY ratios.
- Fewer than 55 rows in long-lag: median of all observations.
- Zero rows: 0.0. One row: that value.

Deviation from parent: The short-lag branch now uses the seasonal-bridge ratio
instead of pure persistence, which better captures ascending/descending influenza
seasons over the two-week gap between last observation and target.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: seasonal-bridge ratio
            base = float(df["admissions"].iloc[-1])

            # Find A: nearest row to target_end_date - 364 days (within 7 days)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs_a = (df["date"] - target_analogue_date).abs()
            a_idx = date_diffs_a.idxmin()
            a_diff_days = int(date_diffs_a.min().days)

            # Find B: nearest row to last_observed_date - 364 days (within 7 days)
            last_analogue_date = last_observed_date - pd.Timedelta(days=364)
            date_diffs_b = (df["date"] - last_analogue_date).abs()
            b_idx = date_diffs_b.idxmin()
            b_diff_days = int(date_diffs_b.min().days)

            A = float(df.loc[a_idx, "admissions"]) if a_diff_days <= 7 else None
            B = float(df.loc[b_idx, "admissions"]) if b_diff_days <= 7 else None

            if A is not None and B is not None:
                if B > 0:
                    r = A / B
                    r = float(np.clip(r, 0.5, 2.0))
                    prediction = base * r
                else:
                    prediction = A if A > 0 else base
            elif A is not None:
                prediction = A if A > 0 else base
            else:
                prediction = base
        else:
            # Long-lag: seasonal-ratio adjusted annual analogue (unchanged from parent)
            if n_rows >= 55:
                # Step 1: Find target's annual analogue
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A = float(df.loc[target_analogue_idx, "admissions"])

                # Step 2: For last 4 observations, find their annual analogues
                last_4 = df.iloc[-4:]
                ratios = []
                for _, row in last_4.iterrows():
                    obs_date = row["date"]
                    obs_value = float(row["admissions"])
                    analogue_date = obs_date - pd.Timedelta(days=364)
                    date_diffs = (df["date"] - analogue_date).abs()
                    analogue_idx = date_diffs.idxmin()
                    analogue_value = float(df.loc[analogue_idx, "admissions"])
                    if analogue_value > 0:
                        ratios.append(obs_value / analogue_value)

                # Step 3 & 4: Compute median ratio and decide
                if len(ratios) >= 2:
                    R = float(np.median(ratios))
                    if 0.5 <= R <= 2.0:
                        prediction = A * R
                    else:
                        prediction = A
                else:
                    prediction = A
            else:
                prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
