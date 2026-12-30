# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 360.65487021755996, "summary": "For long_lag, current data are far before target; the previous year's same calendar window predicts November, scaled by latest current level relative to previous year's corresponding spring level. | Prior-year seasonal analogue with latest-level ratio for weekly Texas influenza\nhospital admissions forecasting.\n\nMechanism:\n- Find the previous year's value at the target calendar date (target_anch"}, {"node_id": "n008", "status": "PASS", "mae": 489.91122138624394, "summary": "When the current season is in a strong upswing or downdswing, the parent's single-ratio approach assumes the current-to-prior-year ratio is constant across the season, which fails during rapid chang | Trend-projected seasonal blend for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio)\n  as in the parent.\n- Fit"}, {"node_id": "n019", "status": "PASS", "mae": 479.3184941135167, "summary": "For origins with lag > 100 days, the ratio of current level to prior-year level is an unreliable predictor of the ratio at the target date because seasonal dynamics shift over months. Damping the ra | Damped ratio for long-lag seasonal prediction of weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio) as in the p"}, {"node_id": "n041", "status": "PASS", "mae": 373.3625149782645, "summary": "The single-nearest-row anchor is sensitive to date misalignment when the prior-year season changes rapidly near the target date. A distance-weighted average of all prior-year rows within ±21 days of | Distance-weighted multi-analogue seasonal anchor for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Instead of selecting a single nearest prior-year row as the seasonal anchor, we compute"}]
```

# Selected parent result

```json
{"mae": 373.3625149782645, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Distance-weighted multi-analogue seasonal anchor for weekly Texas influenza hospital admissions.

Mechanism:
- Instead of selecting a single nearest prior-year row as the seasonal anchor, we compute
  a distance-weighted average of ALL prior-year rows within ±21 days of the anchor date.
  Weight for each row = 1.0 / (1.0 + abs(date_diff_days)).
- This reduces sensitivity to date misalignment when the prior-year season changes rapidly
  near the target date (e.g., 2023-11-11=427 vs 2023-11-25=534, a 25% change over 2 weeks).
- The ratio (latest_admission / recent_anchor) scales the target anchor to account for
  year-over-year level shifts.
- If ratio is out of [0.1, 5.0] or recent_anchor is zero/non-finite, use target_anchor directly.
- Fallback: if no prior-year rows found at ±21 days, expand to ±35. If still none,
  use median of all admissions. Clip final prediction to 0.

Check trace (short_lag case):
  target_end_date = 2024-11-23
  target_ref_date = 2024-11-23 - 365 = 2023-11-23
  Rows within ±21 days of 2023-11-23 (window 2023-11-02 to 2023-12-14):
    2023-11-25: diff=2, weight=1/3, admissions=534
    2023-11-11: diff=12, weight=1/13, admissions=427
    (possibly other rows in window)
  target_anchor = (534*(1/3) + 427*(1/13) + ...) / ((1/3) + (1/13) + ...)
  With just these two: (178 + 32.85) / (0.3333 + 0.0769) = 210.85 / 0.4103 ≈ 514

  last_date = 2024-11-09, latest_admission = 182
  recent_ref_date = 2024-11-09 - 365 = 2023-11-09
  Rows within ±21 days of 2023-11-09 (window 2023-10-19 to 2023-11-30):
    2023-11-11: diff=2, weight=1/3
    2023-11-25: diff=16, weight=1/17
    (possibly others)
  recent_anchor = weighted average of those rows

  ratio = 182 / recent_anchor (expected in [0.1, 5.0])
  prediction = target_anchor * ratio
"""

import json
import os
import numpy as np
import pandas as pd


def weighted_anchor(df, ref_date, tolerance_days=21):
    """
    Compute distance-weighted average of admissions for rows within tolerance_days of ref_date.
    Weight = 1.0 / (1.0 + abs(date_diff_days)) for each row.
    Returns None if no rows found in the window.
    """
    mask = (df["date"] >= ref_date - pd.Timedelta(days=tolerance_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=tolerance_days)
    )
    window = df[mask]

    if window.empty:
        return None

    date_diffs = (window["date"] - ref_date).abs().dt.total_seconds() / 86400.0
    weights = 1.0 / (1.0 + date_diffs.values.astype(float))
    values = window["admissions"].values.astype(float)

    total_weight = weights.sum()
    if total_weight == 0:
        return None

    return float(np.average(values, weights=weights))


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Step 2: Compute target_ref_date = target_end_date - 365 days
        target_ref_date = target_end_date - pd.Timedelta(days=365)

        # Step 3: Find target_anchor with distance-weighted average
        target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=21)
        if target_anchor is None:
            target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=35)
        if target_anchor is None:
            # Fallback: median of all admissions
            prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

        # Step 5: Compute recent_anchor
        recent_ref_date = last_date - pd.Timedelta(days=365)
        recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=21)
        if recent_anchor is None:
            recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=35)

        # Steps 6-8: Compute prediction using ratio
        if (
            recent_anchor is not None
            and recent_anchor > 0
            and np.isfinite(recent_anchor)
        ):
            ratio = latest_admission / recent_anchor
            if np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
                prediction = target_anchor * ratio
            else:
                prediction = target_anchor
        else:
            # recent_anchor is zero, None, or non-finite: use target_anchor directly
            prediction = target_anchor

        # Step 9: Clip to nonnegative
        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
