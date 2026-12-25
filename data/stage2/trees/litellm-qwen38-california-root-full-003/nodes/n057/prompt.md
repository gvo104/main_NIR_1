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
{"direction_id": "n027-d001", "hypothesis": "A multiplicative seasonal ratio (recent level divided by same-period-last-year level) applied to the target's seasonal anchor captures both the seasonal position and the year-over-year level shift. This outperforms linear trend extrapolation which ignores the known seasonal structure and overfits to 6 noisy points. Expected benefit: improved accuracy on the 28 short-lag origins by leveraging the strong seasonal signal (e.g., anchor 459 vs trend prediction ~181).", "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days = (target_end_date - last_obs_date).days. If target_lag_days <= 28 and len(df) >= 53: (1) Find seasonal_anchor = admissions value at the row closest to (target_end_date - 364 days). (2) For each of the last 4 observations at date d_i, find the row closest to (d_i - 364 days); compute ratio_i = admissions(d_i) / admissions(d_i - 364 days) where denominator > 0. (3) If at least 2 valid ratios exist: prediction = seasonal_anchor * mean(valid_ratios). (4) If fewer than 2 valid ratios: fall back to the parent's linear trend (last 6 obs, OLS, extrapolate steps = max(1, target_lag_days//7)). If target_lag_days > 28: use single-point seasonal naive (row closest to target_end_date - 364 days; fallback to nearest row, then overall mean). Fallback for zero denominators: skip that ratio pair; if all pairs have zero denominators, use linear trend. Enforce nonnegative and finite output.", "rationale": "The persistence baseline (MAE 525.77) nearly matches n005 (MAE 508.50), showing the linear trend adds only ~22 MAE per short-lag origin over persistence. The seasonal anchor (e.g., 459 at 2023-11-25 for target 2024-11-23) carries strong predictive signal that the linear trend completely discards, while the ratio method uses it directly.", "title": "Seasonal ratio method for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Prediction equals 459 (anchor at 2023-11-25) times the mean of valid seasonal ratios; one known ratio is 142/231≈0.615, so prediction should be approximately 270–300, substantially above the linear trend's ~181."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 566.7570068027209. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Window Average for Long-Lag with Linear Trend for Short-Lag

Mechanism:
- Short-lag (target_lag_days <= 28): OLS linear regression on last 6 observations
  (minimum 3), extrapolated to the correct future position matching target_end_date.
  Specifically, steps = max(1, target_lag_days // 7), predict at x = n + (steps - 1).
- Long-lag (target_lag_days > 28): Compute anchor_date = target_end_date - 364 days.
  Select all history rows where |date - anchor_date| <= 7 days and take their mean.
  If no rows within ±7 days, expand to ±14 days and take the mean.
  If still no rows, fall back to the parent's seasonal naive logic: nearest row,
  mean of nearest rows on either side, or overall mean.
  For history with fewer than 53 rows, use day-of-year matching with ±10 day wrap-around.

Applicability:
- The window average reduces variance in the seasonal anchor estimate compared to
  using a single point 52 weeks prior, while preserving the seasonal signal.
- This is particularly beneficial for the 7 long-lag origins where the parent
  uses a single-point seasonal naive.

Deviation from planner direction: None. The implementation follows the direction
exactly: ±7 day window first, then ±14 day expansion, then fallback.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28 and len(df) >= 3:
        # Short-lag: linear trend extrapolation on last 6 (or fewer, min 3)
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # Corrected horizon: extrapolate to match target_end_date
        steps = max(1, target_lag_days // 7)
        predict_x = n + (steps - 1)
        prediction = intercept + slope * predict_x
    else:
        # Long-lag or insufficient data: seasonal window average
        if len(df) >= 3:
            anchor_date = target_end_date - timedelta(days=364)
            date_diff = (df["date"] - anchor_date).dt.days.abs()

            # Step 1: try ±7 days
            mask_7 = date_diff <= 7
            if mask_7.sum() >= 1:
                prediction = float(df.loc[mask_7, "admissions"].mean())
            else:
                # Step 2: expand to ±14 days
                mask_14 = date_diff <= 14
                if mask_14.sum() >= 1:
                    prediction = float(df.loc[mask_14, "admissions"].mean())
                else:
                    # Step 3: fallback to parent's logic
                    if len(df) >= 53:
                        closest_idx = date_diff.idxmin()
                        closest_diff = int(date_diff.loc[closest_idx])

                        if closest_diff <= 14:
                            prediction = float(df.loc[closest_idx, "admissions"])
                        else:
                            before = df[df["date"] < anchor_date]
                            after = df[df["date"] > anchor_date]

                            if len(before) > 0 and len(after) > 0:
                                val_before = float(before.iloc[-1]["admissions"])
                                val_after = float(after.iloc[0]["admissions"])
                                prediction = (val_before + val_after) / 2.0
                            elif len(before) > 0:
                                prediction = float(before.iloc[-1]["admissions"])
                            elif len(after) > 0:
                                prediction = float(after.iloc[0]["admissions"])
                            else:
                                prediction = float(df["admissions"].mean())
                    else:
                        # Day-of-year matching with wrap-around for shorter history
                        target_doy = target_end_date.dayofyear
                        df_doy = df["date"].dt.dayofyear
                        doy_diff = (df_doy - target_doy).abs()
                        doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                        mask = doy_diff_wrapped <= 10
                        if mask.sum() > 0:
                            prediction = float(df.loc[mask, "admissions"].mean())
                        else:
                            prediction = float(df["admissions"].mean())
        else:
            # Fewer than 3 rows (shouldn't occur given data ranges)
            prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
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
