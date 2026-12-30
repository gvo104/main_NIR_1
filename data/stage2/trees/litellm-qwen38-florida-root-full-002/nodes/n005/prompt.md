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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "The raw annual analogue ignores that the current epidemic may be stronger or weaker than last year at the same calendar point. Scaling the analogue by the ratio of the most recent observation to its last-year equivalent captures current intensity. The guard ensures the scale is only applied when both reference points are in the same seasonal window (±42 days), preventing spurious cross-season ratios.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute lookup_date = target_end_date - 364 days. Find the annual analogue value A (exact match, then ±14-day nearest, then median fallback). 3. Find the last observation (date L, value V). Compute L_ly = L - 364 days. Find the value E at L_ly in history (exact match, then ±14-day nearest). 4. If E is found and |L_ly - lookup_date| ≤ 42 days and E > 0: scale = V / E; clamp scale to [0.2, 5.0]; forecast = A * scale. 5. Else: forecast = A (raw annual analogue). 6. Clamp forecast to max(0, forecast). 7. Write {\"prediction\": forecast} to ./working/prediction.json. Fallback: if no analogue found at all, use median of history.", "rationale": "In the short_lag case, the last observation (2024-11-09, value 347) corresponds to last year's 2023-11-11 (value 462), only 14 days from the lookup date 2023-11-25. The ratio 347/462≈0.75 indicates the current season is running at ~75% of last year's intensity, suggesting the true target is well below the raw analogue of 701. In the long_lag case, the last-year-equivalent (2023-04-29) is ~203 days from the lookup (2023-11-18), so the guard correctly disables scaling and falls back to the raw analogue.", "title": "Scaled seasonal analogue with seasonal-proximity guard", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Forecast ≈ 526 (annual analogue 701 scaled by 347/462 ≈ 0.751) because last-year-equivalent 2023-11-11 is 14 days from lookup 2023-11-25, within the 42-day guard window."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 667.2857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue forecast for weekly Florida influenza hospital admissions.

Mechanism: Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
Search history for that exact date. If found, forecast = its admissions value.
Fallback: if not found, search ±14 days for nearest available date; if still not found,
use median of all history values.

Applicability: Works for both short and long lag regimes since it only requires
the prior year's same-week data to be in history (guaranteed for all 35 origins
given 83+ rows spanning ~16 months).

No training, no fitting. Deterministic.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lookup date: 364 days (52 weeks) before target_end_date
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Primary: exact date match
    exact_match = df[df["date"] == lookup_date]

    if len(exact_match) > 0:
        forecast = float(exact_match.iloc[0]["admissions"])
    else:
        # Fallback 1: search ±14 days for nearest available date
        lower = lookup_date - pd.Timedelta(days=14)
        upper = lookup_date + pd.Timedelta(days=14)
        mask = (df["date"] >= lower) & (df["date"] <= upper)
        candidates = df[mask].copy()

        if len(candidates) > 0:
            candidates["distance"] = (candidates["date"] - lookup_date).abs()
            candidates = candidates.sort_values("distance")
            forecast = float(candidates.iloc[0]["admissions"])
        else:
            # Fallback 2: median of all history values
            forecast = float(df["admissions"].median())

    # Ensure nonnegative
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
