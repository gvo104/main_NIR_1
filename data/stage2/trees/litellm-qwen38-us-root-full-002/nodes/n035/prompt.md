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

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "During the flu season growth phase, the geometric mean of the last 3-4 consecutive week-over-week admission ratios extrapolated one week forward captures the accelerating trajectory more responsively than a static seasonal analogy. Expected effect: competitive or superior MAE on short-lag origins where the current season's growth pace differs from last year's, particularly during rapid ramp-up weeks.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv sorted by date.\n2. Compute lag_days = (target_end_date - last_observed_date).days.\n3. If lag_days > 28: prediction = analogue_value (same fallback chain as parent: exact match, ±7 days, month median, last-52 median, 0).\n4. If lag_days <= 28 (short-lag branch):\n   a. Take the last 4 consecutive observations from history (or fewer if < 4 rows exist).\n   b. If fewer than 3 observations: fall back to single YoY ratio (last_value / prior_year_value × analogue), or raw analogue if prior unavailable.\n   c. Compute consecutive ratios: r_i = v[i] / v[i-1] for i from len-1 down to 1 (most recent first).\n   d. Filter: keep only ratios where v[i-1] > 0 (avoid division by zero).\n   e. If no valid ratios: fall back to single YoY ratio or raw analogue.\n   f. geo_mean = exp(mean(log(r_i)) for valid r_i).\n   g. prediction = last_value * geo_mean.\n5. Clamp prediction to [0, inf); replace NaN/inf with 0.\n6. Write {\"prediction\": prediction} to ./working/prediction.json.\n\nRequired inputs: history.csv (need ≥3 consecutive rows for 2+ ratios). Fallback chain: <3 rows → single YoY ratio → raw analogue → 0.", "rationale": "The parent assumes the current season's shape is a fixed multiple of last year's (YoY ratio is constant across the season). However, the short_lag case shows rapidly changing week-over-week growth (ratios 1.95, 1.35, 1.75 over the last 3 weeks), indicating the season is in an accelerating phase where a local momentum signal may outperform a static seasonal scaling.", "title": "Geometric-mean week-over-week growth extrapolation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Short-lag branch; last 4 values are 548,1070,1440,2516 giving ratios 1.953,1.346,1.747; geo_mean≈1.664; prediction = 2516×1.664 ≈ 4186, in range [3500,5000]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6391.081457874323. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recency-weighted YoY ratio for short lags.

Mechanism:
1. Compute analogue_date = target_end_date - 364 days (52 weeks, same day-of-week).
   Find the analogue value using a fallback chain:
   - Exact match at analogue_date
   - Closest date within ±7 days
   - Median of previous-year rows in target month ± 1 month
   - Median of last 52 rows
   - 0 (final fallback)

2. Compute lag_days = (target_end_date - last_observed_date).days.

3. If lag_days <= 28 (short-lag branch):
   - Take up to 8 most recent historical rows whose dates are within 56 days
     of last_date.
   - For each such row at date d with value v:
     * prior_date = d - 364 days
     * Look up prior value at prior_date (exact or within ±7 days)
     * If prior value is finite and > 0:
       ratio_i = v / prior_value
       weight_i = exp(-0.5 * floor((last_date - d).days / 7))
   - If sum of weights > 0:
     weighted_ratio = sum(w_i * r_i) / sum(w_i)
     prediction = analogue_value * weighted_ratio
   - Else fall back to parent single last-observation ratio (if its prior
     value is > 0), otherwise raw analogue_value.

4. If lag_days > 28: prediction = analogue_value (no ratio applied).

5. Clamp to [0, inf), replace NaN/inf with 0.

Applicability: For short-lag origins (≤28 days), the current season's amplitude
is better estimated by several recent current/prior-year ratios than by the
last observation alone. The recency weighting gives more influence to the most
recent pairs while still capturing the trend over the past ~8 weeks.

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

    # Ensure admissions are numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 1: Compute analogue value
    analogue_value = find_analogue_value(df, target_end_date)

    # Step 2: Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    # Step 3: Apply YoY ratio logic
    if lag_days <= 28:
        # Short-lag branch: recency-weighted ratio from up to 8 recent rows
        # Take up to 8 most recent rows within 56 days of last_date
        cutoff = last_observed_date - pd.Timedelta(days=56)
        recent_mask = (df["date"] >= cutoff) & (df["date"] <= last_observed_date)
        recent_df = df[recent_mask].tail(8).reset_index(drop=True)

        weighted_sum = 0.0
        weight_total = 0.0

        for i in range(len(recent_df)):
            d = recent_df.loc[i, "date"]
            v = float(recent_df.loc[i, "admissions"])

            if not np.isfinite(v) or v < 0:
                continue

            prior_date = d - pd.Timedelta(days=364)
            prior_value = find_value_near_date(df, prior_date, tolerance_days=7)

            if prior_value is not None and np.isfinite(prior_value) and prior_value > 0:
                ratio = v / prior_value
                weeks_ago = math.floor((last_observed_date - d).days / 7)
                weight = math.exp(-0.5 * weeks_ago)
                weighted_sum += weight * ratio
                weight_total += weight

        if weight_total > 0:
            weighted_ratio = weighted_sum / weight_total
            prediction = analogue_value * weighted_ratio
        else:
            # Fallback: parent single last-observation ratio
            last_obs_value = float(df["admissions"].iloc[-1])
            prior_year_date = last_observed_date - pd.Timedelta(days=364)
            prior_year_value = find_value_near_date(
                df, prior_year_date, tolerance_days=7
            )

            if (
                prior_year_value is not None
                and np.isfinite(prior_year_value)
                and prior_year_value > 0
            ):
                ratio = last_obs_value / prior_year_value
                prediction = analogue_value * ratio
            else:
                prediction = analogue_value
    else:
        # Long lag: no ratio applied
        prediction = analogue_value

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
