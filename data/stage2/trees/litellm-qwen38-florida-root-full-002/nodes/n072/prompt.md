# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "For the seven 161-203-day origins, a 52-week additive ETS fitted on only about 83 weekly rows can collapse to a nearly constant multi-week forecast; scaling the last released level by the prior-year relative movement from the last-date season to the target-date season should make each long-lag target date produce a different finite forecast and reduce repeated stale long-lag predictions.", "implementation_instructions": "Keep the same file input/output interface and preserve the parent short-lag branch for lag_days <= 28. For lag_days > 28: filter history to dates <= issue_date, let L be the last finite nonnegative admissions and last_date its date. Set target_52 = target_end_date - 364 days and last_52 = last_date - 364 days; if no history date is within 7 days, retry with 365 days. Find A_t at target_52 and A_l at last_52. If A_t is finite nonnegative and A_l is finite positive: s = A_t / A_l; clip s to [0.5, 4.0]; prediction = L * (1.0 + 0.25 * (s - 1.0)). If A_t is finite nonnegative but A_l is missing or zero, prediction = 0.5 * L + 0.5 * A_t. If A_t is missing, prediction = median of the last 8 finite nonnegative admissions; if that median is missing, use L. Clip to nonnegative and ensure finite. This uses only released rows and deterministic operations only.", "rationale": "The fixed long_lag case contains last_value 266 on 2024-04-27, target-prior 652 on 2023-11-18, and last-prior 137 on 2023-04-29, so a target-date-dependent long-lag signal is available from released history even when the 52-week ETS cannot resolve the season.", "title": "Long-lag relative-seasonal persistence", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "long-lag branch: A_t=652 from 2023-11-18, A_l=137 from 2023-04-29, L=266; s=4.76 clipped to 4, prediction=266*(1+0.25*(4-1))=465.5, a finite value not equal to the repeated last value 266."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 407.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
52-week Holt-Winters for long lag with anchor fallback.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28 (short-lag regime):
  - Damped seasonal-ratio persistence (same as parent)
- If lag_days > 28 (long-lag regime):
  - weeks = max(1, int(round(lag_days / 7)))
  - If at least 52 rows available:
    - Fit ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52,
      dampening_trend=True, initialization_method='estimated', maxiter=100)
    - prediction = forecast(weeks)[-1]
  - If fit fails, fewer than 52 rows, or nonfinite result:
    - Fall back to parent long branch: nearest history date to (target_end_date - 365 days) within 28 days
    - If found and finite nonnegative, use that value; otherwise last_value
- Clip to nonnegative and write finite prediction.

Applicability: For long lead times (161-203 days), the 52-week additive Holt-Winters
model uses the current level, damped trend, and seasonal state to forecast 23-29 weeks
ahead. This should improve long-lag forecasts when the current season level differs
from last year, reducing repeated prior-year-only long-lag predictions.

Deviation: None. The implementation follows the direction exactly.
"""

import json
import os
import math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value at the history date closest to target_date,
    accepting only dates within max_days. Returns None if no suitable date found."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        val = df["admissions"].iloc[closest_idx]
        if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
            return float(val)
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Sort by date and retain only finite nonnegative admissions
        df = df.sort_values("date").reset_index(drop=True)
        df = df[
            df["admissions"].apply(
                lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            )
        ].reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            lag_days = (target_end_date - last_date).days

            if lag_days <= 28:
                # Short-lag regime: damped seasonal-ratio persistence
                target_prior = target_end_date - timedelta(days=364)
                last_prior = last_date - timedelta(days=364)

                A_t = find_nearest_value(df, target_prior, max_days=7)
                A_l = find_nearest_value(df, last_prior, max_days=7)

                if A_l is None or A_l <= 0:
                    prediction = last_value
                elif A_t is None:
                    prediction = last_value
                else:
                    ratio = A_t / A_l
                    if 0.5 <= ratio <= 2.0:
                        prediction = last_value * (1.0 + 0.5 * (ratio - 1.0))
                    else:
                        prediction = last_value
            else:
                # Long-lag regime: 52-week Holt-Winters with fallback
                weeks = max(1, int(round(lag_days / 7)))
                prediction = None

                if len(df) >= 52:
                    try:
                        from statsmodels.tsa.holtwinters import ExponentialSmoothing

                        values = df["admissions"].values.astype(float)
                        model = ExponentialSmoothing(
                            values,
                            trend="add",
                            seasonal="add",
                            seasonal_periods=52,
                            dampening_trend=True,
                            initialization_method="estimated",
                        )
                        fit = model.fit(maxiter=100)
                        fc = fit.forecast(weeks)
                        pred_val = float(fc.iloc[-1])
                        if math.isfinite(pred_val):
                            prediction = pred_val
                    except Exception:
                        prediction = None

                # Fallback: parent long branch (prior-year anchor)
                if prediction is None:
                    target_prior = target_end_date - timedelta(days=365)
                    date_diffs = (df["date"] - target_prior).abs()
                    min_diff = date_diffs.min()

                    if min_diff <= timedelta(days=28):
                        closest_idx = date_diffs.idxmin()
                        val = df["admissions"].iloc[closest_idx]
                        if (
                            isinstance(val, (int, float))
                            and math.isfinite(val)
                            and val >= 0
                        ):
                            prediction = float(val)
                        else:
                            prediction = last_value
                    else:
                        prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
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
