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

sample_id: n055. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d001", "hypothesis": "For long-lag origins the parent's 42-day guard discards the current season's YoY level. If the latest available season is systematically higher or lower than the same date last year, a shrunk cross-season ratio applied to the prior-year target analogue should improve the 161-203 day origins.", "implementation_instructions": "Read task.json and history.csv; parse dates, sort ascending. Use calendar days. If no rows, write 0.0. find(x)=exact admissions at x, else nearest within 14 days (ties earlier), else None. A=find(T-364 days); if None, A=median(admissions), if no history 0.0. Let (v,d)=last row and lag=(T-d).days. If lag<=42: e=find(d-364 days); if e is not None and e>0: pred=A*clamp(v/e,0.2,5.0); else pred=A. If lag>42: e=find(d-364 days); if e is not None and e>0: raw=v/e; scale=0.5+0.5*raw; scale=clamp(scale,0.5,2.0); pred=A*scale; otherwise pred=A. Make pred finite and nonnegative, then write JSON with key prediction and value pred.", "rationale": "long_lag has target 2024-11-16 with last observation 2024-04-27=266 while 2023-04-29=137, but the parent's proximity guard would return plain A=652; the roughly 2x spring level shift is available information the parent discards.", "title": "Long-lag shrunk cross-season intensity ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "T=2024-11-16; lookup 2023-11-18 gives A=652; last 2024-04-27=266 maps to 2023-04-29=137; lag=203 so shrunk cross-season branch outputs 652*0.5*(1+266/137) ~959."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 456.0427819232641. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Median YoY ratio scaling for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
2. Find the annual analogue value A at lookup_date (exact match, then ±14-day nearest, then median fallback).
3. For the last 3 observations (d1 most recent, d2, d3 oldest), compute each one's
   last-year-equivalent date di_ly = di - 364 days.
4. For each di_ly, find value Ei in history using ±14-day window.
5. For each i where Ei is found and Ei > 0, compute ratio_i = vi / Ei.
6. Seasonal-proximity guard: if d1_ly is >42 days from lookup_date, forecast = A.
7. Otherwise:
   - If >= 2 ratios available: scale = median(ratios)
   - If 1 ratio: scale = that ratio
   - If 0 ratios: forecast = A
8. Clamp scale to [0.2, 5.0].
9. forecast = max(0, A * scale).

Deviation from parent: Replaces the recency-weighted mean (weights 0.5/0.3/0.2) with the
median of available ratios. The median is more robust to a single extreme ratio caused by
an anomalous recent observation, reducing MAE on origins where one of the last 3 observations
is an outlier relative to its seasonal position.

Applicability: Most beneficial when the most recent 1-2 observations spike or dip relative
to their seasonal position, where the weighted mean would be pulled toward the outlier.
"""

import json
import os
import numpy as np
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

    # Step 3-7: Multi-observation median ratio scaling
    n = len(df)
    if n < 1:
        forecast = A
    else:
        # Get last up to 3 observations (ascending date order)
        last_obs = df.tail(3).reset_index(drop=True)
        k = len(last_obs)  # 1, 2, or 3

        ratios = []
        d1_ly = None

        for i in range(k):
            obs_date = last_obs.iloc[i]["date"]
            obs_val = float(last_obs.iloc[i]["admissions"])
            obs_ly = obs_date - pd.Timedelta(days=364)

            # Find Ei at obs_ly
            Ei, found_Ei = find_value_at_date(df, obs_ly, window_days=14)

            if found_Ei and Ei > 0:
                ratio = obs_val / Ei
                ratios.append(ratio)

            # Track d1_ly (most recent observation's ly date)
            if i == k - 1:
                d1_ly = obs_ly

        # Step 6: Seasonal-proximity guard
        if d1_ly is not None:
            proximity_days = abs((d1_ly - lookup_date).days)
            if proximity_days > 42:
                forecast = A
            else:
                # Step 7: Apply scaling using median
                if len(ratios) >= 2:
                    scale = float(np.median(ratios))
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
    forecast = max(0.0, float(forecast))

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
