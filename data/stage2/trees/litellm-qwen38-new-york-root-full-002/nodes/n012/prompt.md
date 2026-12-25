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

sample_id: n012. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d000", "hypothesis": "For lag <=60 days, the latest released week and its positive week-over-week change are more predictive than an 8-week EWMA; using last + 0.5*positive change captures seasonal onset while damping noise. For lag >60 days, the closest observation to target_end_date - 364 days directly estimates the target week's seasonal level. Expected to lower MAE in the 28 short-lag origins and avoid peak-ratio distortion in the 7 delayed origins.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, keep rows with date <= issue_date, sort by date. If no rows, prediction=0. Let last_date and last_val be the final row, and lag_days=(target_end_date-last_date).days. If lag_days<=60: if at least 2 rows, prediction=last_val+0.5*max(0.0,last_val-prev_val); if one row, prediction=that value; if none, 0. If lag_days>60: anchor=target_end_date-364 days; choose the closest row within 28 days of anchor and use its admissions. If none, use median admissions in target_end_date.month in target_end_date.year-1; if none, median of all admissions; if none, 0. No division is used, so no zero-denominator case; replace nonfinite values by 0 and clamp to >=0. Write ./working/prediction.json as {\"prediction\": value}.", "rationale": "short_lag recent_rows show 2024-11-02 admissions 15 rising to 2024-11-09 admissions 55, which the parent EWMA would damp; parent MAE 698.32 is worse than persistence 370.46 and annual analogue 532.71, indicating smoothing and peak scaling may hurt.", "title": "Damped recent trend for short lag; unscaled 364-day analogue for long lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "lag=14 uses the short branch and returns 75, calculated from 2024-11-09=55 and 2024-11-02=15 as 55+0.5*(55-15)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 698.3228605552474. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Peak-scaled seasonal with EWMA for short-lag origins.

Mechanism:
- Short-lag (lag_days <= 60): Exponential weighted moving average of the last 8 observations
  with a half-life of 4 weeks (decay = 0.5^(1/4) per week). This captures recent trend
  while reducing sensitivity to single-week noise.
- Long-lag (lag_days > 60): Annual analogue (closest observation to target_end_date - 364d)
  scaled by the ratio of the most recent season peak to the prior season peak.
  This accounts for inter-annual severity variation in flu seasons.

Season detection: A 'season' is a contiguous period where admissions > 50, bounded by
gaps of 4+ consecutive weeks with admissions <= 50. The current (possibly incomplete)
season is included so that its peak-so-far can be compared to the prior season's peak.

Fallbacks:
- If only one season is identifiable (cannot compute ratio), use unadjusted annual analogue.
- If no annual analogue within ±28 days, use median of same month previous year,
  then median of all observations.
- Final clamp to max(0, value).

Deviation from direction: The direction says "most recent complete season peak." We interpret
this as the most recent season (including the current incomplete one) since even an incomplete
season has a well-defined peak-so-far that is meaningful for severity comparison. This is
necessary to produce the expected behavior on the control input where the 2023-2024 season
is still ongoing at the end of history.
"""

import json
import os
import numpy as np
import pandas as pd


def find_seasons(values, threshold=50, gap_weeks=4):
    """
    Identify seasons as contiguous periods where values > threshold,
    separated by gaps of at least gap_weeks consecutive observations <= threshold.

    Returns list of (start_idx, end_idx) inclusive tuples for each season.
    """
    n = len(values)
    if n == 0:
        return []

    active = values > threshold

    # Find all maximal active runs
    runs = []
    i = 0
    while i < n:
        if active[i]:
            start = i
            while i < n and active[i]:
                i += 1
            runs.append((start, i - 1))
        else:
            i += 1

    if not runs:
        return []

    # Merge runs separated by fewer than gap_weeks inactive observations
    merged = [runs[0]]
    for run in runs[1:]:
        prev_end = merged[-1][1]
        gap = run[0] - prev_end - 1  # number of inactive observations between
        if gap >= gap_weeks:
            merged.append(run)
        else:
            merged[-1] = (merged[-1][0], run[1])

    return merged


def compute_ewma(values, n_periods=8, half_life=4):
    """
    Compute weighted average of the last n_periods values.
    Most recent value gets weight 1, one week older gets decay, etc.
    decay = 0.5^(1/half_life) per week.
    """
    values = np.array(values, dtype=float)
    if len(values) == 0:
        return 0.0

    # Take last n_periods
    recent = values[-n_periods:] if len(values) >= n_periods else values
    n = len(recent)

    # Decay factor per week: after half_life weeks, weight is halved
    decay = 0.5 ** (1.0 / half_life)

    # recent[0] is oldest, recent[n-1] is most recent
    # Weight for recent[j] = decay^(n-1-j), so most recent gets decay^0 = 1
    exponents = np.arange(n - 1, -1, -1, dtype=float)
    weights = decay**exponents

    total_weight = np.sum(weights)
    if total_weight == 0:
        return float(np.mean(recent))

    forecast = np.sum(weights * recent) / total_weight
    return float(forecast)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"]
    values = df["admissions"].values.astype(float)
    last_observed_date = dates.iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # SHORT-LAG: EWMA of last 8 observations
        forecast = compute_ewma(values, n_periods=8, half_life=4)
    else:
        # LONG-LAG: Peak-scaled annual analogue
        # Step a: Find annual analogue (closest to target_end_date - 364d)
        target_minus_1yr = target_end_date - pd.Timedelta(days=364)
        date_diff = (dates - target_minus_1yr).abs()

        annual_analogue = None

        # Try within ±14 days first
        mask_14 = date_diff <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14].copy()
            candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
            closest_idx = candidates["diff"].idxmin()
            annual_analogue = float(df.loc[closest_idx, "admissions"])

        # Try within ±28 days
        if annual_analogue is None:
            mask_28 = date_diff <= pd.Timedelta(days=28)
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
                closest_idx = candidates["diff"].idxmin()
                annual_analogue = float(df.loc[closest_idx, "admissions"])

        # Step b: Identify season peaks
        seasons = find_seasons(values, threshold=50, gap_weeks=4)

        peak_ratio = None
        if len(seasons) >= 2:
            recent_start, recent_end = seasons[-1]
            prior_start, prior_end = seasons[-2]
            recent_peak = float(np.max(values[recent_start : recent_end + 1]))
            prior_peak = float(np.max(values[prior_start : prior_end + 1]))

            if prior_peak > 0:
                peak_ratio = recent_peak / prior_peak
                # Clip to [0.5, 3.0] to avoid extreme scaling
                peak_ratio = max(0.5, min(3.0, peak_ratio))

        # Step c: Apply scaling
        if annual_analogue is not None:
            if peak_ratio is not None:
                forecast = annual_analogue * peak_ratio
            else:
                # Fallback: only one season identifiable
                forecast = annual_analogue
        else:
            # No annual analogue found; use further fallbacks
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1

            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                forecast = float(df.loc[mask_month_prev, "admissions"].median())
            else:
                mask_month = df["date"].dt.month == target_month
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())
                else:
                    forecast = float(np.median(values))

    # Clamp to nonnegative and ensure finite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = float(np.median(values))
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
