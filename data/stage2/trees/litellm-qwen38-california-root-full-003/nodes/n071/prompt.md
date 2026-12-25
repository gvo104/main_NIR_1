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

sample_id: n071. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d001", "hypothesis": "The same-week-last-year value captures the upcoming seasonal shape (e.g., a rising peak in December-January), and scaling it by the ratio of this year's most recent observation to last year's same-period observation adjusts for year-to-year intensity differences. This should outperform pure persistence when the season is in a rising phase and the inter-year shape is similar, because persistence ignores the expected seasonal acceleration.", "implementation_instructions": "1. Read task.json and history.csv. Parse dates, sort by date. 2. Retain only rows with date <= min(issue_date, target_end_date). 3. If no rows remain, write 0.0. 4. Compute lag_days = (target_end_date - last_retained_date).days. 5. If lag_days <= 28: a) Compute target_ly = target_end_date - 364 days. Find the retained row closest to target_ly (within ±14 days); call its value ly_target. b) Compute recent_ly_date = last_retained_date - 364 days. Find the retained row closest to recent_ly_date (within ±14 days); call its value ly_recent. c) If ly_target and ly_recent both exist and ly_recent > 0: ratio = last_retained_admissions / ly_recent; forecast = ly_target * ratio. d) Fallback: if ly_target not found or ly_recent <= 0 or not finite, fall back to pure persistence (last_retained_admissions). 6. If lag_days > 28: same seasonal median fallback as parent. 7. Clamp to [0, inf]; if nonfinite, write 0.0.", "rationale": "The parent discards all seasonal information in the short-lag branch. The calendar_rows for the short_lag case show 2023-11-25=459 and 2023-11-11=231, indicating a strong seasonal rise last year from 231 to 459 over two weeks. If this year's season tracks a similar shape at a different intensity, the ratio approach captures the expected acceleration that pure persistence (142) would miss.", "title": "Seasonal ratio scaling for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Branch taken: short-lag seasonal ratio. ly_target=459 (2023-11-25), ly_recent=231 (2023-11-11), this_year_recent=142 (2024-11-09). Forecast = 459 * (142/231) ≈ 282.2. The ratio branch is taken because both seasonal references exist and ly_recent > 0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 629.3399999999999. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Weighted recent-3 average for short-lag with seasonal fallback for weekly
California influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort by date.
2. Retain only rows with date <= min(issue_date, target_end_date) to ensure
   no future or unreleased observations are used.
3. If no rows remain, write 0.0.
4. Compute lag_days = target_end_date - max(retained date).
5. If lag_days <= 28 days: take the last 3 retained observations (or fewer
   if <3 rows exist). Compute weighted sum with weights [0.5, 0.35, 0.15]
   applied from most recent to oldest. If only 2 rows, use weights
   [0.6, 0.4]. If only 1 row, use that value.
6. Otherwise (long gap): compute target_ly = target_end_date - 364 days,
   collect retained rows within ±14 days of target_ly, and write their
   median. If no rows fall in that window, write the admission value of
   the retained row closest to target_ly.
7. If the final value is nonfinite or negative, write 0.0.

Applicability: The short-lag branch (<=28 days) uses a weighted average of
the most recent 3 observations to reduce week-to-week noise while remaining
responsive to the current level. The seasonal fallback handles long gaps
where the latest observation is too stale to be informative about the
target week.

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Filter: retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    # --- Edge case: no rows remain ---
    if len(df) == 0:
        write_prediction(0.0)
        return

    # --- Compute lag_days ---
    last_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: weighted average of last up to 3 observations
        n = len(df)
        if n >= 3:
            v1 = float(df["admissions"].iloc[-1])  # most recent
            v2 = float(df["admissions"].iloc[-2])
            v3 = float(df["admissions"].iloc[-3])
            pred = 0.5 * v1 + 0.35 * v2 + 0.15 * v3
        elif n == 2:
            v1 = float(df["admissions"].iloc[-1])
            v2 = float(df["admissions"].iloc[-2])
            pred = 0.6 * v1 + 0.4 * v2
        else:  # n == 1
            pred = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: seasonal fallback
        target_ly = target_end_date - pd.Timedelta(days=364)
        window_start = target_ly - pd.Timedelta(days=14)
        window_end = target_ly + pd.Timedelta(days=14)

        mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        in_window = df[mask]

        if len(in_window) >= 1:
            pred = float(in_window["admissions"].median())
        else:
            # Fallback: single closest observation to target_ly
            diffs = (df["date"] - target_ly).abs()
            idx = diffs.idxmin()
            pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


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
