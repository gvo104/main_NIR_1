# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n088. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d000", "hypothesis": "Averaging all available prior-year values at the target week reduces variance compared to a single analogue. For the 7 long-lag origins (161-203 day gaps), the history spans ~1.5 years, so at least one (often two) prior autumn values exist. The mean of multiple analogues is more stable than any single one, and avoids the noisy spring-ratio scaling that inflated the parent's MAE by ~12 points over n020.", "implementation_instructions": "1. Parse task.json for target_end_date; read history.csv sorted by date.\n2. Compute lag_days = (target_end_date - last_obs_date).days.\n3. If lag_days <= 28: prediction = last observed admissions (unchanged persistence).\n4. If lag_days > 28: multi-year autumn ensemble:\n   a. For k = 1, 2, 3: compute target_k = target_end_date - k*364 days.\n   b. For each target_k, find the nearest date in history within ±21 days. Collect all found values into a list `analogue_values`.\n   c. If len(analogue_values) >= 1: prediction = mean(analogue_values).\n   d. If no analogue found at all: fall back to sinusoid (two-harmonic if n>=100, one-harmonic if n>=52, nearest same-week-last-year otherwise).\n5. Clip prediction to max(0, pred).\n6. Fallback for zero denominators: not applicable here since we only average, no division.\n7. Write {\"prediction\": pred} to ./working/prediction.json.", "rationale": "The parent (n043, MAE 361.63) is worse than n020 (MAE 349.74) solely because of the spring scale factor. The scale uses a single spring point ratio (last_y/prior_y) which is extremely noisy with one data point per numerator and denominator. Meanwhile, the history for long-lag origins (83 rows, ~1.5 years) contains values from two prior autumn periods that the parent discards by only using the nearest prior-year date.", "title": "Multi-year autumn ensemble for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "The code must find 2023-11-18 (123) as the k=1 analogue (within 21 days of 2024-11-16 minus 364 = 2023-11-18) and also search for a k=2 analogue near 2022-11-19. Prediction equals the mean of all found analogue values (at least 123; if a 2022 autumn value exists in the 83-row history, it is included in the average). No spring-ratio scaling is applied."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 361.62857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag spring-scaled prior-year analogue for weekly NY influenza hospital admissions.

Mechanism:
1. Parse task.json for target_end_date and history.csv for observations.
2. Compute lag_days = (target_end_date - last_obs_date).days
3. If lag_days <= 28: prediction = last observed admissions (persistence)
4. If lag_days > 28: use spring-scaled prior-year analogue:
   a. Find base: nearest history date to (target_end_date - 364 days) within 21 days
   b. If base exists, find prior_y: nearest history date to (last_date - 364 days) within 28 days
   c. If prior_y > 0: compute shrunk interannual spring scale
      raw = last_y / prior_y; r = 1 + 0.5*(raw - 1); r clipped to [0.5, 2.0]
      pred = base * r
   d. If prior_y missing or zero: pred = base (unscaled)
   e. If no base: fall back to sinusoid
5. Clip to max(0, pred)

Rationale: For origins with 161-203 day lags (target is autumn peak, latest obs is late spring),
the current year's spring level may differ from prior year's spring level. By computing the
ratio of current spring to prior spring and applying a shrunk version of that ratio to the
prior year's autumn analogue, we capture the interannual level shift that the parent's
unscaled analogue ignores.

Deviation from parent: Only the lag_days > 28 branch is modified. The parent used the raw
prior-year target analogue without scaling. This version applies a capped interannual spring
scale to account for level shifts between seasons.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, y, target_end_date, n):
    """Sinusoid method used as fallback when no close analogue exists."""
    doy = dates.dt.dayofyear.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
                np.sin(4 * np.pi * doy / 365.25),
                np.cos(4 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
                np.sin(4 * np.pi * target_doy / 365.25),
                np.cos(4 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    elif n >= 52:
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    else:
        # For very short histories, use nearest observation to same week last year
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def find_nearest_date(dates, target_date, max_days):
    """Find the index of the date in `dates` closest to `target_date` within `max_days`.
    Ties choose the earlier date. Returns index or None if not found."""
    diffs = (dates - target_date).dt.days.values
    abs_diffs = np.abs(diffs)
    min_abs = float(np.min(abs_diffs))
    if min_abs > max_days:
        return None
    # Find all indices with minimum absolute difference
    candidates = np.where(abs_diffs == min_abs)[0]
    if len(candidates) > 1:
        # Choose the earlier date among ties
        candidate_dates = dates.iloc[candidates]
        earliest_pos = int(np.argmin(candidate_dates.values))
        return int(candidates[earliest_pos])
    return int(candidates[0])


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        # Compute lag: days from last observation to target_end_date
        last_obs_date = df["date"].iloc[-1]
        last_y = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: use persistence (last observed value)
            pred = last_y
        else:
            # Long-lag: spring-scaled prior-year analogue
            # Step a: Find base (nearest to target_end_date - 364 days within 21 days)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            base_idx = find_nearest_date(df["date"], target_last_year, 21)

            if base_idx is not None:
                base = float(df["admissions"].iloc[base_idx])

                # Step b: Find prior_y (nearest to last_date - 364 days within 28 days)
                prior_date = last_obs_date - pd.Timedelta(days=364)
                prior_idx = find_nearest_date(df["date"], prior_date, 28)

                if prior_idx is not None:
                    prior_y = float(df["admissions"].iloc[prior_idx])
                    if prior_y > 0:
                        # Step c: Compute shrunk interannual spring scale
                        raw = last_y / prior_y
                        r = 1.0 + 0.5 * (raw - 1.0)
                        r = min(max(r, 0.5), 2.0)
                        pred = base * r
                    else:
                        # prior_y is zero: unscaled base
                        pred = base
                else:
                    # No prior_y found: unscaled base
                    pred = base
            else:
                # No base found: fall back to sinusoid
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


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
