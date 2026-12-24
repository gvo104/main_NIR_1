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

sample_id: n057. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d001", "hypothesis": "For stale origins targeting peak flu season, the single most recent prior-year same-week value is a better predictor than the multi-year median because it captures the most current season's intensity, strain, and reporting patterns. The median dilutes a strong recent peak with weaker older seasons.", "implementation_instructions": "Read task.json and history.csv as in the parent. Filter history to rows on or before issue_date. Compute gap. If gap <= 60: use the parent's spike-capped persistence logic unchanged. If gap > 60: iterate k=1,2,3,...; for each k compute anchor = target_end_date - 364*k days; find rows within 7 days of anchor. Use the admissions value from the first k that yields at least one match (i.e., the most recent prior year). If no k yields a match (anchor before first history date with no rows within 7 days), fall back to overall median of history['admissions']. Ensure forecast is finite and nonnegative before writing.", "rationale": "The parent's stale branch averages across all available prior years, which can under-predict when the most recent season was stronger than earlier ones. The 2023-11-18 value of 360 (visible in the long_lag calendar_rows) likely represents a more recent and relevant seasonal intensity than a 2022 value that the median would blend in.", "title": "Most-recent-year seasonal analogue for stale origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "Enters stale branch (gap=203>60). k=1 anchor is 2023-11-18; history contains that date with admissions=360. Forecast = 360 (single most-recent-year value, no median with k=2)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 531.9428571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Spike-capped persistence for short-lag origins.

Mechanism: When the gap between the last released observation and the target
end date is <= 60 days, we use a spike-capped persistence forecast. The last
admissions value is capped at 2x the median of the last 4 weeks (or fewer if
history has fewer rows, minimum 2). This prevents single-week spikes from
inflating the forecast while leaving normal weeks unchanged.

When the gap > 60 days (stale origins), we use the multi-year same-week
seasonal median from the parent.

Fallbacks:
- If fewer than 2 rows available, use last_admissions directly.
- If last_admissions is missing or nonfinite, use med4.
- If history is empty, output 0.

No division is used. All date alignment is via calendar dates from task.json.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def stale_branch(history, target_end_date):
    """Parent's multi-year same-week seasonal median for stale targets."""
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
        return float(np.median(candidates))

    # Fallback: parent's one-year nearest 14-day analogue
    analogue_date = target_end_date - timedelta(days=364)
    analogue_ts = pd.Timestamp(analogue_date)
    dist_days = (history["date"] - analogue_ts).abs().dt.days
    min_dist_idx = dist_days.idxmin()
    min_dist = int(dist_days.loc[min_dist_idx])

    if min_dist <= 14:
        return float(history.loc[min_dist_idx, "admissions"])
    else:
        # Fallback 1: ISO week match in the analogue's ISO year
        iso_year, iso_week, _ = analogue_date.isocalendar()
        iso_cal = history["date"].dt.isocalendar()
        mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
        candidates2 = history.loc[mask, "admissions"]

        if len(candidates2) > 0:
            return float(candidates2.median())
        else:
            # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
            year = analogue_date.year
            nov_start = pd.Timestamp(year=year, month=11, day=1)
            jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
            mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
            candidates3 = history.loc[mask2, "admissions"]

            if len(candidates3) > 0:
                return float(candidates3.median())
            else:
                # Fallback 3: overall median
                return float(history["admissions"].median())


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

    if gap <= 60:
        # Short-lag branch: spike-capped persistence
        last_admissions = history["admissions"].iloc[-1]

        # Get last 4 values (or fewer if history has fewer rows, minimum 2)
        n = min(4, len(history))
        n = max(n, 2)
        last_n = history["admissions"].iloc[-n:]
        med4 = float(np.median(last_n))

        if len(history) < 2:
            # Fewer than 2 rows: use last_admissions directly
            if (
                pd.notna(last_admissions)
                and np.isfinite(last_admissions)
                and last_admissions >= 0
            ):
                forecast = float(last_admissions)
            else:
                forecast = 0.0
        elif (
            pd.notna(last_admissions)
            and np.isfinite(last_admissions)
            and last_admissions >= 0
        ):
            if last_admissions > 2.0 * med4:
                forecast = 2.0 * med4
            else:
                forecast = float(last_admissions)
        else:
            # If last_admissions is missing or nonfinite, use med4
            forecast = med4
    else:
        # Stale branch: multi-year same-week seasonal median
        forecast = stale_branch(history, target_end_date)

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))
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
