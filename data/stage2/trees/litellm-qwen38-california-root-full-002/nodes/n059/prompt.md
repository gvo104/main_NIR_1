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

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "The parent's additive blend (0.7*P + 0.3*S) is suboptimal when seasonal variation is large relative to the current level. A multiplicative model (current_level × seasonal_ratio) better captures the interaction between level and season, particularly when the current season's intensity differs from last year's, reducing MAE on origins where the season is milder or stronger than the analogue.", "implementation_instructions": "For short-lag origins (gap <= 60 days): (1) Level = median of the last 4 admissions (use last 3 if only 3 available; use last 1 if only 1). (2) S = 52-week seasonal anchor (same logic as parent: nearest row to target_end_date - 364 days within 14 days, with fallbacks). (3) Find corresponding last-year rows: for each of the last 4 current dates, look for a row within 7 days of (date - 364 days). Collect all found values. (4) If at least 1 corresponding last-year row found with value > 0: seasonal_ratio = S / median(corresponding_last_year_values). Forecast = Level * seasonal_ratio, clipped to [0, 5*Level]. (5) If no corresponding last-year rows found or all zero: fall back to parent's additive blend 0.7*P + 0.3*S. (6) If S nonfinite, use Level. For long-lag origins: retain parent's branch unchanged. Required inputs: history.csv, task.json. Fallback: if history has fewer than 2 rows, use the single available value or 0.", "rationale": "In the short_lag case, P=142 but S=459 (2023-11-25), a 3.2x difference. The additive blend gives 237, which is an arithmetic mean that may not reflect the true multiplicative relationship. The recent 4-week median is 109.5, and the 52-week analogue is 459, implying a seasonal multiplier of ~4.2x over the base level. A multiplicative model (109.5 × seasonal_ratio) would produce a different, potentially more accurate estimate than the additive blend.", "title": "Multiplicative level-times-seasonal-index model", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09", "2023-11-11"], "expected": "Multiplicative branch taken (2023-11-11:231 is a valid corresponding last-year row). Level = median(70,130,89,142) = 109.5. S = 459. seasonal_ratio = 459/231 ≈ 1.99. Forecast ≈ 109.5 × 1.99 ≈ 218, distinct from parent's additive 237."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 498.9828571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recent-level seasonal blend for short-lag origins.

Mechanism:
- For short-lag origins (gap <= 60 days between latest history date and target_end_date):
  P = admissions at the latest history date (persistence signal).
  S = 52-week seasonal anchor: nearest row to (target_end_date - 364 days) within 14 days;
      fallback: median of rows in the analogue's ISO year+week;
      fallback: median of Nov 1 – Jan 31 in the analogue calendar year;
      fallback: overall median.
  Forecast = 0.7 * P + 0.3 * S.
  If S is missing/nonfinite, use P; if P is missing/nonfinite, use S.

- For long-lag origins (gap > 60 days):
  Retain the parent's stale branch: multi-year same-week seasonal median
  (rows within 7 days of target_end_date - 364*k for k=1,2,...) scaled by
  the latest valid same-week-last-year ratio clipped to [0.5, 1.5].

This direction improves on the parent by incorporating the current-season
level (persistence) at short lead times, where the 52-week analogue alone
may be far from the true level if the current season is milder or stronger.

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

    if gap <= 60:
        # Short-lag branch: blend persistence with 52-week seasonal anchor
        P = float(history["admissions"].iloc[-1])

        # Compute S using parent's 52-week logic
        S = parent_logic(history, target_end_date)

        # Handle nonfinite/missing cases
        if not np.isfinite(S):
            forecast = P
        elif not np.isfinite(P):
            forecast = S
        else:
            forecast = 0.7 * P + 0.3 * S
    else:
        # Long-lag branch: parent's multi-year same-week seasonal median with scale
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
