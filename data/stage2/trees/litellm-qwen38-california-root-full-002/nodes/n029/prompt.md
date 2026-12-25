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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "For the 161-203 day lead times, the multi-year same-week median captures target-season phase, but the parent's current-season scale can be computed from out-of-season spring rows and small denominators. Using a scale only when an available current-season row is paired with its 52-week prior row, otherwise scale=1.0, should remove spurious inflation or deflation on long-lag origins while preserving the intended seasonal median.", "implementation_instructions": "Keep the parent interface and filter history to date <= issue_date. If gap <= 60, use the parent short branch unchanged. If gap > 60: build the parent multi-year candidate set from anchors target_end_date - 364*k days within 7 days while anchor >= first history date; base = median(candidates), or fall back to the parent 52-week logic if none exist. For scale, define the target in-season window as the four consecutive calendar months beginning one month before target month, wrapping December to January, so November includes October through January. Scan history from latest backward and consider only dates d whose month is in that window. For each such d, find the nearest row to d - 364 days within 14 days, breaking ties by earlier date; if prior_admissions > 0, set ratio = clip(d_admissions / prior_admissions, 0.5, 1.5) and stop; skip prior_admissions <= 0. If no valid in-season pair is found, scale = 1.0. Forecast = max(0, base * scale), replacing nonfinite values with 0. Required inputs are the released history and task dates. Zero denominators are skipped, and missing in-season pairs fall back to scale 1.0.", "rationale": "In long_lag, target_end_date is 2024-11-16, latest released row is 2024-04-27 with admissions 151, and the parent's backward scan would pair it with 2023-04-29 with admissions 26, producing a clipped 1.5 multiplier even though no 2024 November observation is available.", "title": "Season-gated stale-season scale", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "gap=203 selects the stale branch; 2023-11-18=360 is the 52-week seasonal candidate, while 2024-04-27/2023-04-29 is out-of-season, so scale=1.0 and the forecast is the un-scaled seasonal median."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 932.5857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year same-week seasonal median with current-season scale factor.

Mechanism: For long-lag origins (gap > 60 days), we:
1. Build the same multi-year same-week candidate set as the parent:
   rows within 7 days of target_end_date - 364*k for k=1,2,...
   while anchor >= first history date. Base = median of those admissions.
2. Compute a scale factor by scanning history from latest backward:
   for each date d, find the nearest row to d-364 within 14 days
   (ties choose earlier date). If that prior admissions > 0, set
   ratio = d_admissions / prior_admissions, clip to [0.5, 1.5],
   use as scale, and stop. If no valid ratio found, scale = 1.0.
3. Forecast = max(0, base * scale).

For short-lag origins (gap <= 60), use the parent's 52-week analogue logic.

This approach captures seasonal phase via the multi-year median while
incorporating current-season level information via the latest valid
same-week-last-year ratio, addressing the issue that the parent's stale
median discards current-season dynamics.

No deviation from the selected direction was necessary.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def parent_logic(history, target_end_date):
    """Parent's original 52-week analogue logic with fallbacks."""
    analogue_date = target_end_date - timedelta(days=364)
    analogue_ts = pd.Timestamp(analogue_date)

    dist_days = (history["date"] - analogue_ts).abs().dt.days
    min_dist_idx = dist_days.idxmin()
    min_dist = int(dist_days.loc[min_dist_idx])

    if min_dist <= 14:
        forecast = float(history.loc[min_dist_idx, "admissions"])
    else:
        # Fallback 1: ISO week match in the analogue's ISO year
        iso_year, iso_week, _ = analogue_date.isocalendar()
        iso_cal = history["date"].dt.isocalendar()
        mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
        candidates = history.loc[mask, "admissions"]

        if len(candidates) > 0:
            forecast = float(candidates.median())
        else:
            # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
            year = analogue_date.year
            nov_start = pd.Timestamp(year=year, month=11, day=1)
            jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
            mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
            candidates2 = history.loc[mask2, "admissions"]

            if len(candidates2) > 0:
                forecast = float(candidates2.median())
            else:
                # Fallback 3: overall median
                forecast = float(history["admissions"].median())

    return forecast


def find_nearest_row(history, target_date, max_days=14):
    """
    Find the nearest row in history to target_date within max_days.
    Ties are broken by choosing the earlier date.
    Returns the row (Series) or None if no row within max_days.
    """
    target_ts = pd.Timestamp(target_date)
    dist_days = (history["date"] - target_ts).abs().dt.days
    min_dist = int(dist_days.min())

    if min_dist > max_days:
        return None

    # Get all rows with minimum distance
    min_mask = dist_days == min_dist
    min_rows = history.loc[min_mask]

    if len(min_rows) == 0:
        return None

    # Ties choose earlier date
    min_rows_sorted = min_rows.sort_values("date")
    return min_rows_sorted.iloc[0]


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep rows on or before issue_date
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    latest_history_date = history["date"].iloc[-1].to_pydatetime()
    gap = (target_end_date - latest_history_date).days

    if gap > 60:
        # Stale branch: multi-year same-week seasonal median with scale
        first_history_date = history["date"].iloc[0].to_pydatetime()
        candidates = []

        k = 1
        while True:
            anchor = target_end_date - timedelta(days=364 * k)
            if anchor < first_history_date:
                break
            anchor_ts = pd.Timestamp(anchor)
            mask = (history["date"] - anchor_ts).abs().dt.days <= 7
            rows = history.loc[mask, "admissions"]
            candidates.extend(rows.tolist())
            k += 1

        if len(candidates) > 0:
            base = float(np.median(candidates))

            # Find scale factor by scanning from latest backward
            scale = 1.0
            for i in range(len(history) - 1, -1, -1):
                d = history["date"].iloc[i]
                d_admissions = float(history["admissions"].iloc[i])
                prior_date = d.to_pydatetime() - timedelta(days=364)
                nearest = find_nearest_row(history, prior_date, max_days=14)
                if nearest is not None:
                    prior_admissions = float(nearest["admissions"])
                    if prior_admissions > 0:
                        ratio = d_admissions / prior_admissions
                        scale = float(np.clip(ratio, 0.5, 1.5))
                        break

            forecast = base * scale
        else:
            # No seasonal candidates found; fall back to parent's logic
            forecast = parent_logic(history, target_end_date)
    else:
        # Short-lag branch: parent's original 52-week logic
        forecast = parent_logic(history, target_end_date)

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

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
