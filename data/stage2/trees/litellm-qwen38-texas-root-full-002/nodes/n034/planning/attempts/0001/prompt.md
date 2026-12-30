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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 538.3956462585035, "summary": "In short_lag, admissions may have momentum; a least-squares trend over the last 6 weeks extrapolated to target_end captures acceleration or decay. | Recent 6-week linear trend forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Fit a least-squares linear trend (y = a + b*t) to the last 6 weekly\nobservations, then extrapolate to "}, {"node_id": "n007", "status": "PASS", "mae": 557.2943475572047, "summary": "For long-lag origins (target 161-203 days ahead), the prior-year target-period value alone ignores inter-annual level shifts. Adjusting it by the ratio of the most recent observation to its own prio | Ratio-adjusted seasonal forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Short-lag (target within 28 days of last observation): Fit a least-squares\n  linear trend to the last 6"}, {"node_id": "n016", "status": "PASS", "mae": 343.0133117760015, "summary": "At the 14-day short-lag origins, the target week is in the same seasonal phase as its 52-week-prior week. Adjusting that prior-year target by the ratio of the latest observed week to its 52-week-pri | 52-week seasonal-ratio forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Short-lag (target within 28 days of last observation): Use the 52-week-prior\n  target value adjusted by "}, {"node_id": "n034", "status": "PASS", "mae": 431.6761207980635, "summary": "Averaging the 52-week ratio over the last 3-4 weeks reduces single-week noise in the inter-annual level estimate, yielding more stable predictions at the 28 short-lag origins where the parent's sing | Multi-week ratio averaging for short-lag seasonal-ratio forecast.\n\nMechanism:\n- Short-lag (target within 28 days of last observation): Instead of using a\n  single ratio from the last observation, it"}]
```

# Selected parent result

```json
{"mae": 431.6761207980635, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Multi-week ratio averaging for short-lag seasonal-ratio forecast.

Mechanism:
- Short-lag (target within 28 days of last observation): Instead of using a
  single ratio from the last observation, iterate over the last min(4, n) rows.
  For each row, compute its 52-week-prior date (row_date - 364 days) and find
  the closest observation within 14 days. If both the current value and the
  prior value exist and the prior value > 0, record the ratio current/prior.
  Compute the arithmetic mean of all valid ratios. Multiply this mean ratio by
  the prior-year target value (find_closest at target - 52 weeks).

  Fallbacks:
  - If fewer than 2 valid ratios are found, fall back to the parent's
    single-week ratio (prior_target_val * last_val / prior_anchor_val).
  - If no valid ratios, use prior_target_val directly.
  - If prior_target_val is None, use median of last min(12, n) observations.
  - If n == 0, prediction = 0.

- Long-lag (target more than 28 days beyond last observation): Use the
  52-week-prior target value directly.

Control check (n034):
- last_date=2024-11-09, last_val=182, target_end_date=2024-11-23, lag=14d
- prior_target = 2024-11-23 - 364d = 2023-11-25 -> closest obs 2023-11-25 -> 534
- Last 4 rows: 2024-10-19(46), 2024-10-26(63), 2024-11-02(95), 2024-11-09(182)
- For 2024-11-09: prior_date = 2023-11-11 -> closest obs 2023-11-11 -> 427
  ratio = 182/427 ≈ 0.426
- If at least 2 valid ratios found, prediction = 534 * mean(ratios)
- Expected prediction in range [150, 350]
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest(df, target_date, max_days=14):
    """Find the closest observation to target_date within max_days.
    Ties broken by earliest date. Returns admissions value (float) or None."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff.days > max_days:
        return None
    mask = date_diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]
    if len(candidates) == 0:
        return None
    diffs = (candidates["date"] - target_date).abs()
    min_diff_val = diffs.min()
    tied = candidates[diffs == min_diff_val]
    if len(tied) > 1:
        tied = tied.sort_values("date")
    return float(tied["admissions"].iloc[0])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= cutoff].sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        lag_days = (target - last_date).days

        if lag_days <= 28:
            prior_target_val = find_closest(df, target - pd.Timedelta(days=364))

            # Multi-week ratio averaging over last min(4, n) rows
            k = min(4, n)
            recent = df.iloc[-k:]
            ratios = []

            for i in range(len(recent)):
                row_date = recent["date"].iloc[i]
                row_val = float(recent["admissions"].iloc[i])
                prior_date = row_date - pd.Timedelta(days=364)
                prior_val = find_closest(df, prior_date)
                if prior_val is not None and prior_val > 0:
                    ratios.append(row_val / prior_val)

            if len(ratios) >= 2:
                # Main mechanism: mean of multi-week ratios
                mean_ratio = float(np.mean(ratios))
                if prior_target_val is not None:
                    prediction = prior_target_val * mean_ratio
                else:
                    k2 = min(12, n)
                    prediction = float(df["admissions"].iloc[-k2:].median())
            else:
                # Fallback: parent's single-week ratio
                prior_anchor_val = find_closest(df, last_date - pd.Timedelta(days=364))
                if prior_target_val is not None:
                    if prior_anchor_val is not None and prior_anchor_val > 0:
                        prediction = prior_target_val * last_val / prior_anchor_val
                    else:
                        prediction = prior_target_val
                else:
                    k2 = min(12, n)
                    prediction = float(df["admissions"].iloc[-k2:].median())
        else:
            # Long-lag: use prior-year target directly
            prior_target_val = find_closest(df, target - pd.Timedelta(days=364))
            if prior_target_val is not None:
                prediction = prior_target_val
            else:
                k2 = min(12, n)
                prediction = float(df["admissions"].iloc[-k2:].median())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
