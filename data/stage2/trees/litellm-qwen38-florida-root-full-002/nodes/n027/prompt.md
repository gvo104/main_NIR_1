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

sample_id: n027. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d001", "hypothesis": "For short-lag origins (14 days, 28 of 35), the most recent observation carries strong level information that the pure seasonal analogue discards. Blending persistence with the scaled analogue, weighted by lag distance (w = min(1, lag/56)), should improve MAE on the dominant short-lag subset while preserving the analogue for long-lag origins where persistence is stale.", "implementation_instructions": "Read task.json and history.csv. Compute lag_days = (target_end_date - last_obs_date).days. Compute persistence P = last observation value. Compute scaled analogue S: lookup_date = target_end_date - 364; find A (exact, ±14-day, median fallback); find E at (last_obs_date - 364) with ±14-day window; if E > 0 and |d1_ly - lookup_date| ≤ 42, S = A * clamp(last_obs/E, 0.2, 5.0); else S = A. Compute w = min(1.0, lag_days / 56.0). forecast = (1 - w) * P + w * S. Clamp to max(0, forecast). Write to ./working/prediction.json. Fallback: if no observations, forecast = A.", "rationale": "The persistence baseline (n000, MAE 407.74) outperforms the parent (n012, MAE 431.66), showing the parent's multi-ratio scaling introduces net error for short-lag origins. A lag-adaptive blend retains the seasonal context (which gave n005 its MAE of 369.16) while recovering the level signal that pure persistence captures.", "title": "Lag-adaptive persistence-analogue blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "lag=203 days → w=1.0; guard fails (d1_ly=2023-04-27, lookup=2023-11-18, distance=205 days > 42) → S=A=652; forecast = 0×266 + 1×652 = 652"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 431.65526702857136. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-observation recency-weighted scale factor for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
2. Find the annual analogue value A at lookup_date (exact match, then ±14-day nearest, then median fallback).
3. For the last 3 observations (d1 most recent, d2, d3 oldest), compute each one's
   last-year-equivalent date di_ly = di - 364 days.
4. For each di_ly, find value Ei in history using ±14-day window.
5. For each i where Ei is found and Ei > 0, compute ratio_i = vi / Ei.
6. If at least 2 ratios available: scale = weighted_mean(ratios) with weights [0.5, 0.3, 0.2]
   (normalized by sum of available weights), clamped to [0.2, 5.0].
   If only 1 ratio: use it directly (same as parent).
   If 0 ratios: forecast = A.
7. Seasonal-proximity guard: the most recent di_ly must be within 42 days of lookup_date;
   otherwise forecast = A.
8. forecast = A * scale, clamped to max(0, forecast).

Deviation from plan: The plan's step 7 formula "(0.5*ratio_1 + 0.3*ratio_2 + 0.2*ratio_3) /
(sum of available weights)" is implemented exactly as stated. When all 3 ratios are available,
the denominator is 1.0 and the formula reduces to the standard weighted mean. When fewer are
available, the normalization ensures the scale is still a proper weighted average.

Applicability: Reduces variance from single-observation outliers by combining multiple
year-over-year ratios with recency weighting. Most beneficial for short-lag origins where
the last observation might be an outlier relative to the recent trend.
"""

import json
import os
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns (value, found) where found is True if a match was found
    within window_days of target_date.
    """
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"]), True

    # ±window_days nearest
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - target_date).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"]), True

    return None, False


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Step 1: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 2: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)

    if not found_A:
        # Fallback: median of all history values
        A = float(df["admissions"].median())

    # Step 3-6: Multi-observation recency-weighted scale
    n = len(df)
    if n < 1:
        forecast = A
    else:
        # Get last up to 3 observations (ascending date order)
        last_obs = df.tail(3).reset_index(drop=True)
        k = len(last_obs)  # 1, 2, or 3

        # Weights for d1 (most recent), d2, d3 (oldest)
        # last_obs is ascending: index 0 is oldest, index k-1 is most recent
        # So index i corresponds to position (k-1-i) from most recent
        # d1 (most recent) -> weight 0.5
        # d2 -> weight 0.3
        # d3 -> weight 0.2
        base_weights = [0.5, 0.3, 0.2]  # indexed by position from most recent

        ratios = []
        available_weights = []
        d1_ly = None

        for i in range(k):
            obs_date = last_obs.iloc[i]["date"]
            obs_val = float(last_obs.iloc[i]["admissions"])
            obs_ly = obs_date - pd.Timedelta(days=364)

            # Position from most recent: k-1-i
            # i=0 (oldest) -> position k-1 from most recent
            # i=k-1 (most recent) -> position 0 from most recent
            pos_from_recent = k - 1 - i

            # Find Ei at obs_ly
            Ei, found_Ei = find_value_at_date(df, obs_ly, window_days=14)

            if found_Ei and Ei > 0:
                ratio = obs_val / Ei
                w = base_weights[pos_from_recent]
                ratios.append(ratio)
                available_weights.append(w)

            # Track d1_ly (most recent observation's ly date)
            if i == k - 1:
                d1_ly = obs_ly

        # Step 7: Seasonal-proximity guard
        if d1_ly is not None:
            proximity_days = abs((d1_ly - lookup_date).days)
            if proximity_days > 42:
                forecast = A
            else:
                # Apply scaling based on number of available ratios
                if len(ratios) >= 2:
                    weighted_sum = sum(r * w for r, w in zip(ratios, available_weights))
                    weight_total = sum(available_weights)
                    scale = weighted_sum / weight_total
                    scale = max(0.2, min(5.0, scale))
                    forecast = A * scale
                elif len(ratios) == 1:
                    scale = ratios[0]
                    scale = max(0.2, min(5.0, scale))
                    forecast = A * scale
                else:
                    forecast = A
        else:
            forecast = A

    # Clamp to nonnegative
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
