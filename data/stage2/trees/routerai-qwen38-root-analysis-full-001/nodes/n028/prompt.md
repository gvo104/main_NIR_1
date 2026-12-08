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

sample_id: n028. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d000", "hypothesis": "The ratio computed from the last 12 observations is noisy and introduces more error than it corrects for inter-seasonal intensity variation. Removing it and using the unscaled annual analogue for long-lag origins should reduce MAE by approximately 772 points (from 7126 toward 6354).", "implementation_instructions": "In the long-lag branch (target_lag_days > 14 and n_rows >= 55), remove all ratio computation logic. Simply find the annual analogue A (closest observation to target_end_date minus 364 days) and set prediction = A. Keep the existing fallbacks: n_rows < 4 returns last value; 4 <= n_rows < 55 with long lag returns median of all admissions. The short-lag branch remains unchanged (linear trend extrapolation). Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback: if no observation exists within 7 days of target_end_date minus 364 days, use the overall median of admissions as A.", "rationale": "n005 (unscaled annual analogue for long-lag, MAE 6353.98) outperformed n013 (ratio-scaled, MAE 7125.92) by 771.94 MAE, indicating the ratio scaling is net harmful across the 7 long-lag origins.", "title": "Remove season-intensity ratio scaling", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-03-30", "2024-04-06"], "expected": "Prediction equals 3422, the annual analogue value at 2023-11-18 (target_end_date 2024-11-16 minus 364 days), with no ratio multiplier applied."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7125.923809523808. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Season-intensity ratio scaling for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 4): Use the parent's
  linear trend extrapolation logic unchanged.
- For long-lag origins (target_lag_days > 14) with sufficient history (n_rows >= 55):
  1. Find the annual analogue A (closest observation to target_end_date - 364 days).
  2. Compute season-intensity ratio: for each of the last 12 observations, find
     the observation closest to (date - 364 days). If found within 4 days and
     value > 0, compute ratio = current / prior. Collect all valid ratios.
  3. If at least 3 valid ratios exist: ratio = clip(median(ratios), 0.5, 3.0).
     Prediction = A * ratio.
  4. If fewer than 3 valid ratios: fall back to A (unscaled annual analogue).
- Fallbacks: n_rows < 4 -> last value; 4 <= n_rows < 55 with long lag -> median.

Applicability: This mechanism addresses the key weakness of the unscaled annual
analogue: inter-seasonal intensity variation. By computing a ratio from overlapping
spring periods (where both current and prior year data are available), we estimate
how much stronger or weaker the current season is relative to the prior year,
and apply that correction to the annual analogue. This is most impactful on the
7 long-lag origins (161-203 day gaps) where the annual analogue alone underpredicts
during strong seasons.

Deviation from plan: None material. The implementation follows the plan exactly,
using a 4-day tolerance for matching observations to their 364-day-prior counterparts.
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
    last_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_date).days

    if target_lag_days <= 14 and n_rows >= 4:
        # Short-lag: linear trend extrapolation (parent logic unchanged)
        n_window = min(6, n_rows)
        window = df.tail(n_window)
        y = window["admissions"].values.astype(float)
        x = np.arange(n_window, dtype=float)

        coeffs = np.polyfit(x, y, 1)
        b = coeffs[0]
        a = coeffs[1]

        if b < 0:
            prediction = float(y[-1])
        else:
            x_target = (n_window - 1) + round(target_lag_days / 7)
            prediction = a + b * x_target
            if prediction < 0:
                prediction = 0.0
    elif n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = float(df["admissions"].iloc[-1])
    elif n_rows < 55:
        # Long-lag but insufficient history for annual analogue
        prediction = float(df["admissions"].median())
    else:
        # Long-lag with sufficient history: season-intensity ratio scaling
        # Step 1: Find annual analogue A (closest observation to target - 364 days)
        target_minus_52 = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - target_minus_52).abs()
        idx_a = date_diffs.idxmin()
        A = float(df.loc[idx_a, "admissions"])

        # Step 2: Compute season-intensity ratio from last 12 observations
        n_ratio_window = min(12, n_rows)
        recent = df.tail(n_ratio_window)

        ratios = []
        for _, row in recent.iterrows():
            d = row["date"]
            target_prior = d - pd.Timedelta(days=364)
            # Find closest observation to target_prior
            diffs = (df["date"] - target_prior).abs()
            idx_closest = diffs.idxmin()
            min_diff = diffs.min()
            # Require within 4 days to ensure correct week matching
            if min_diff <= pd.Timedelta(days=4):
                prior_val = float(df.loc[idx_closest, "admissions"])
                curr_val = float(row["admissions"])
                if prior_val > 0:
                    ratios.append(curr_val / prior_val)

        # Step 3: Apply ratio scaling
        if len(ratios) >= 3:
            ratio = float(np.clip(np.median(ratios), 0.5, 3.0))
            prediction = A * ratio
        else:
            # Fewer than 3 valid ratios: fall back to unscaled annual analogue
            prediction = A

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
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
