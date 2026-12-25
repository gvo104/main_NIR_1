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

sample_id: n073. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d001", "hypothesis": "When the current season's week-over-week growth rate deviates from last year's rate at the same seasonal point, adjusting the YoY-scaled analogue by the relative momentum (damped) captures the trajectory shift that pure seasonal ratio misses, while remaining anchored to the seasonal pattern.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv sorted by date, coerce admissions to numeric, drop NaNs.\n2. Compute lag_days = (target_end_date - last_observed_date).days.\n3. If lag_days > 28: prediction = find_analogue_value(df, target_end_date) with full fallback chain.\n4. If lag_days <= 28:\n   a. Compute base prediction (same as direction 1):\n      - analogue_value = find_analogue_value(df, target_end_date)\n      - prior_year_value = find_value_near_date(df, last_observed_date - 364d, tol=7)\n      - If prior_year_value > 0: base = analogue_value * (last_value / prior_year_value)\n      - Else: base = analogue_value\n   b. Compute current_momentum:\n      - Take last 4 observations (or fewer if < 4 rows).\n      - Compute WoW ratios r_i = v[i]/v[i-1] for consecutive pairs where v[i-1] > 0.\n      - If >= 2 valid ratios: current_momentum = exp(mean(log(r_i))). Else: current_momentum = None.\n   c. Compute last_year_momentum:\n      - Find rows in df within ±21 days of analogue_date (target_end_date - 364d).\n      - If >= 3 such rows exist: compute their consecutive WoW ratios (denominator > 0).\n      - If >= 2 valid ratios: last_year_momentum = exp(mean(log(r_i))). Else: last_year_momentum = None.\n   d. If current_momentum is not None and last_year_momentum is not None and last_year_momentum > 0:\n      momentum_ratio = current_momentum / last_year_momentum\n      adjustment = momentum_ratio ** 0.5  # square-root dampening\n      prediction = base * adjustment\n   e. Else: prediction = base (no momentum correction available).\n5. Clamp: prediction = max(0.0, float(prediction)); if not finite, set to 0.0.\n6. Write {\"prediction\": prediction} to ./working/prediction.json.\n\nRequired inputs: ./input/task.json, ./input/history.csv. Fallback: if history empty write 0.0. If prior_year_value missing/zero, use raw analogue as base. If last_year_momentum unavailable (insufficient rows near analogue), skip correction and use base only.", "rationale": "The parent's pure WoW growth (MAE 5940) captures momentum but ignores seasonal amplitude; n007's pure YoY ratio (MAE 4946) captures amplitude but ignores momentum. A hybrid that uses YoY ratio as the base and momentum as a damped correction should outperform both by capturing both signals without the instability of pure extrapolation.", "title": "Momentum-adjusted seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Short-lag branch. Base≈3976 (same as direction 1). Current WoW ratios from recent rows show strong growth (1440→2516, ratio≈1.75). Last year's momentum near 2023-11-25 computed from history rows in that window. Prediction = base * (momentum_ratio^0.5), expected in range [3000, 5500] reflecting active flu season acceleration."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5940.261382008609. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Geometric-mean week-over-week growth extrapolation.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute lag_days = (target_end_date - last_observed_date).days.
3. If lag_days > 28: prediction = analogue_value (same fallback chain as parent:
   exact match, ±7 days, month median, last-52 median, 0).
4. If lag_days <= 28 (short-lag branch):
   a. Take the last 4 consecutive observations from history (or fewer if < 4 rows).
   b. If fewer than 3 observations: fall back to single YoY ratio
      (last_value / prior_year_value × analogue), or raw analogue if prior unavailable.
   c. Compute consecutive ratios: r_i = v[i] / v[i-1] for i from 1 to len-1.
   d. Filter: keep only ratios where v[i-1] > 0 (avoid division by zero).
   e. If no valid ratios: fall back to single YoY ratio or raw analogue.
   f. geo_mean = exp(mean(log(r_i)) for valid r_i).
   g. prediction = last_value * geo_mean.
5. Clamp prediction to [0, inf); replace NaN/inf with 0.
6. Write {"prediction": prediction} to ./working/prediction.json.

Applicability: During the flu season growth phase, the geometric mean of recent
week-over-week admission ratios extrapolated one week forward captures the
accelerating trajectory more responsively than a static seasonal analogy.
This is particularly useful during rapid ramp-up weeks where the current
season's growth pace differs from last year's.

Deviation: None from the planner direction.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days.
    Returns None if no match found."""
    if len(df) == 0:
        return None

    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        val = float(exact.iloc[0]["admissions"])
        if np.isfinite(val):
            return val
        return None

    # Within tolerance
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        val = float(df.loc[closest_idx, "admissions"])
        if np.isfinite(val):
            return val
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        val = float(exact.iloc[0]["admissions"])
        if np.isfinite(val):
            return val

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        val = float(df.loc[closest_idx, "admissions"])
        if np.isfinite(val):
            return val

    # Fallback 3: Median of rows in same calendar month ±1 month of previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        val = float(candidates3["admissions"].median())
        if np.isfinite(val):
            return val

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    if len(last52) > 0:
        val = float(last52["admissions"].median())
        if np.isfinite(val):
            return val

    # Final fallback
    return 0.0


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days > 28:
        # Long-lag branch: use analogue value directly
        prediction = find_analogue_value(df, target_end_date)
    else:
        # Short-lag branch: geometric mean of week-over-week ratios
        n = min(4, len(df))
        last_n = df.tail(n).reset_index(drop=True)

        if n < 3:
            # Fewer than 3 observations: fall back to single YoY ratio
            last_value = float(df["admissions"].iloc[-1])
            prior_year_date = last_observed_date - pd.Timedelta(days=364)
            prior_year_value = find_value_near_date(
                df, prior_year_date, tolerance_days=7
            )

            if (
                prior_year_value is not None
                and np.isfinite(prior_year_value)
                and prior_year_value > 0
            ):
                ratio = last_value / prior_year_value
                analogue_value = find_analogue_value(df, target_end_date)
                prediction = analogue_value * ratio
            else:
                prediction = find_analogue_value(df, target_end_date)
        else:
            # Compute consecutive ratios from last 4 observations
            values = last_n["admissions"].values
            ratios = []
            for i in range(1, len(values)):
                if (
                    values[i - 1] > 0
                    and np.isfinite(values[i - 1])
                    and np.isfinite(values[i])
                ):
                    r = values[i] / values[i - 1]
                    if r > 0 and np.isfinite(r):
                        ratios.append(r)

            if len(ratios) > 0:
                geo_mean = math.exp(np.mean(np.log(ratios)))
                last_value = float(values[-1])
                prediction = last_value * geo_mean
            else:
                # No valid ratios: fall back to single YoY ratio
                last_value = float(df["admissions"].iloc[-1])
                prior_year_date = last_observed_date - pd.Timedelta(days=364)
                prior_year_value = find_value_near_date(
                    df, prior_year_date, tolerance_days=7
                )

                if (
                    prior_year_value is not None
                    and np.isfinite(prior_year_value)
                    and prior_year_value > 0
                ):
                    ratio = last_value / prior_year_value
                    analogue_value = find_analogue_value(df, target_end_date)
                    prediction = analogue_value * ratio
                else:
                    prediction = find_analogue_value(df, target_end_date)

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or np.isnan(prediction):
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
