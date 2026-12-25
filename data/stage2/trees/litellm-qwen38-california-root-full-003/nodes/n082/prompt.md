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

sample_id: n082. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d000", "hypothesis": "At 14-day lead times, the ratio of the prior-year target week to the prior-year week aligned with the last observation carries seasonal growth that pure persistence discards. Applying that ratio to the last observed admissions should lower MAE on the 28 short-lag origins when both prior-year dates are available, especially in November, and makes forecasts depend on origin-specific prior-year anchors rather than repeated last values.", "implementation_instructions": "Keep parent I/O and sorting. Compute last_date, last_y, and target_lag_days. For target_lag_days <= 28, define anchor_value(anchor): if a history date exactly equals anchor, return that admissions value; otherwise, if rows exist within 14 calendar days of anchor, return their mean; otherwise return None. Let target_anchor=target_end_date-364 days and last_anchor=last_date-364 days. If target_value is finite and last_value is finite and last_value > 0, set prediction = last_y * target_value / last_value. If last_value is missing or zero, set prediction = 0.5*(last_y + target_value) when target_value is finite, else last_y. If any value is nonfinite, set prediction = last_y. Then clip to zero. For target_lag_days > 28, leave the parent long-lag branch unchanged. This provides a zero-denominator fallback and uses only released history rows.", "rationale": "The short_lag fixed input has last observed 2024-11-09=142, target-364=2023-11-25=459, and last_observed-364=2023-11-11=231, so the parent's persistence branch ignores directly released seasonal evidence.", "title": "Short-lag seasonal-ratio persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "target_lag_days=14 selects the modified short-lag branch; exact anchors give 459 and 231, so prediction = 142*459/231 approx 282.16, finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 558.4777777777778. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Harmonic regression for long-lag origins of weekly California influenza
hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = last observed admissions (persistence).
- If target_lag_days > 28:
  - If n >= 104 (at least 2 full years of weekly data): Fit harmonic regression
    y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)
    where t = (date - first_date).days / 7 (week index from first observation).
    Use numpy lstsq on design matrix [1, t, sin, cos].
    Prediction = b0 + b1*target_t + b2*sin(2*pi*target_t/52) + b3*cos(2*pi*target_t/52).
  - If n < 104 or lstsq fails: Fall back to multi-year seasonal average
    (anchor at target_end_date - 364*k, collect within ±14 days, mean).
- Clip to nonnegative, ensure finite.

Rationale: The harmonic model uses all historical data to fit a smooth
seasonal curve, which is more robust than a narrow ±14-day window that
may capture atypical weeks. For long-lag origins where the last observation
is 4-5 months stale, the fitted seasonal cycle extrapolates to the target
date using the parametric annual pattern, reducing sensitivity to single-year
anomalies in the lookup window.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observed value)
        prediction = float(y[-1])
    else:
        # Long lag: try harmonic regression first, fall back to seasonal average
        prediction = None

        if n >= 104:
            try:
                first_date = dates[0]
                t = (dates - first_date).days / 7.0
                target_t = (target_end_date - first_date).days / 7.0

                # Design matrix: [1, t, sin(2*pi*t/52), cos(2*pi*t/52)]
                sin_term = np.sin(2.0 * np.pi * t / 52.0)
                cos_term = np.cos(2.0 * np.pi * t / 52.0)

                A = np.column_stack([np.ones(n), t, sin_term, cos_term])
                coeffs, residuals, rank, sv = np.linalg.lstsq(A, y, rcond=None)

                # Verify full rank for a well-determined solution
                if rank < 4:
                    raise ValueError(f"Design matrix rank deficient: {rank}")

                target_sin = np.sin(2.0 * np.pi * target_t / 52.0)
                target_cos = np.cos(2.0 * np.pi * target_t / 52.0)

                prediction = float(
                    coeffs[0]
                    + coeffs[1] * target_t
                    + coeffs[2] * target_sin
                    + coeffs[3] * target_cos
                )

                if not np.isfinite(prediction):
                    prediction = None
            except Exception:
                prediction = None

        # Fallback: multi-year seasonal average
        if prediction is None:
            collected_values = []
            first_date = dates[0]

            for k in range(1, 10):
                anchor_date = target_end_date - pd.Timedelta(days=364 * k)

                # Stop if even the latest possible matching date is before
                # the first observation
                if anchor_date + pd.Timedelta(days=14) < first_date:
                    break

                date_diffs = np.abs((dates - anchor_date).days).values
                mask = date_diffs <= 14
                if mask.any():
                    collected_values.extend(y[mask].tolist())

            if collected_values:
                prediction = float(np.mean(collected_values))
            else:
                prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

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
