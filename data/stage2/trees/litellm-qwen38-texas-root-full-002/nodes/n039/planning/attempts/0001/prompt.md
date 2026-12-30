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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 360.65487021755996, "summary": "For long_lag, current data are far before target; the previous year's same calendar window predicts November, scaled by latest current level relative to previous year's corresponding spring level. | Prior-year seasonal analogue with latest-level ratio for weekly Texas influenza\nhospital admissions forecasting.\n\nMechanism:\n- Find the previous year's value at the target calendar date (target_anch"}, {"node_id": "n008", "status": "PASS", "mae": 489.91122138624394, "summary": "When the current season is in a strong upswing or downdswing, the parent's single-ratio approach assumes the current-to-prior-year ratio is constant across the season, which fails during rapid chang | Trend-projected seasonal blend for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio)\n  as in the parent.\n- Fit"}, {"node_id": "n018", "status": "PASS", "mae": 490.2469387755103, "summary": "Replacing the parent's multiplicative seasonal scaling (target_anchor × latest/recent_anchor) with additive seasonal differencing (latest + target_anchor − recent_anchor) better captures the expecte | Additive seasonal naive (seasonal differencing) for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day "}, {"node_id": "n039", "status": "PASS", "mae": 469.07453267790726, "summary": "The current season's intensity can be estimated more robustly from several recent contemporaneous current/prior-year pairs than from the last week alone; applying the median scale to the prior-year  | Multi-point current-to-prior-year scale transfer for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day"}]
```

# Selected parent result

```json
{"mae": 469.07453267790726, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Multi-point current-to-prior-year scale transfer for weekly Texas influenza hospital admissions.

Mechanism:
- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day tolerance,
  trying offsets 365/364/366 in order.
- For each of the last up to 4 rows in history, find the prior-year row nearest (date - 365) within
  7-day tolerance (trying 364/366). For each valid pair where prior value > 0, compute the ratio
  current/prior.
- Scale = median of valid ratios (or 1.0 if no valid pairs). If scale is nonfinite, set to 1.0.
- Primary prediction = target_anchor_value * scale (when target_anchor exists and value > 0).
- For short lags (<= 30 days), blend 50/50 with additive seasonal naive + linear trend (parent
  mechanism) to preserve the parent's strength on near-term forecasts.
- Fallbacks: if target_anchor is missing or nonpositive, use latest admission. If prediction is 0
  but latest > 0, use latest. If history is empty, predict 0.
- Clip final prediction to 0.

Deviation from pure direction: for lags <= 30 days, we blend with the parent's additive seasonal
+ trend to avoid regressing on short-horizon origins where the parent already performs well.
This preserves the scale-transfer improvement on long-lag origins while maintaining parent quality
on short-lag origins.

Control check trace (long_lag case):
  target_end_date=2024-11-16, last_date=2024-04-27, latest=150, lag_days=203
  target_anchor: 2024-11-16 - 365d = 2023-11-16 -> nearest 2023-11-18 (373), 2 days away
  Last 4 rows: 2024-04-06=247, 2024-04-13=208, 2024-04-20=190, 2024-04-27=150
  Prior-year matches: only 2024-04-27 -> 2023-04-29=110 (2 days), ratio=150/110=1.3636
  scale = 1.3636
  prediction = 373 * 1.3636 = 508.6 (finite, nonnegative) ✓
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def find_prior_year_row(df, ref_date, tolerance_days=7):
    """
    Find the row in df nearest to (ref_date - 365 days), trying offsets 365, 364, 366.
    Returns the matched row or None.
    """
    for offset in (365, 364, 366):
        target = ref_date - pd.Timedelta(days=offset)
        row = find_nearest_row(df, target, tolerance_days)
        if row is not None:
            return row
    return None


def compute_scale_transfer(df, target_end_date, last_date, latest_admission):
    """
    Compute the multi-point current-to-prior-year scale transfer prediction.
    """
    # Find target_anchor
    target_anchor = find_prior_year_row(df, target_end_date, tolerance_days=7)

    # Compute scale from last up to 4 rows
    n = len(df)
    recent_count = min(4, n)
    recent_df = df.iloc[-recent_count:]

    ratios = []
    for _, row in recent_df.iterrows():
        prior_row = find_prior_year_row(df, row["date"], tolerance_days=7)
        if prior_row is not None:
            prior_value = float(prior_row["admissions"])
            current_value = float(row["admissions"])
            if prior_value > 0:
                ratios.append(current_value / prior_value)

    if ratios:
        scale = float(np.median(ratios))
    else:
        scale = 1.0

    if not np.isfinite(scale):
        scale = 1.0

    # Compute prediction
    if target_anchor is not None:
        target_anchor_value = float(target_anchor["admissions"])
        if target_anchor_value > 0:
            prediction = target_anchor_value * scale
            if prediction == 0 and latest_admission > 0:
                prediction = latest_admission
        else:
            prediction = latest_admission if latest_admission > 0 else 0.0
    else:
        prediction = latest_admission if latest_admission > 0 else 0.0

    return max(0.0, float(prediction))


def compute_additive_seasonal(df, target_end_date, last_date, latest_admission):
    """Compute additive seasonal prediction (parent approach)."""
    target_anchor = find_prior_year_row(df, target_end_date, tolerance_days=7)
    recent_anchor = find_prior_year_row(df, last_date, tolerance_days=7)

    if target_anchor is not None and recent_anchor is not None:
        target_val = float(target_anchor["admissions"])
        recent_val = float(recent_anchor["admissions"])
        return max(0.0, latest_admission + (target_val - recent_val))
    elif target_anchor is not None:
        return max(0.0, float(target_anchor["admissions"]))
    elif recent_anchor is not None:
        return max(0.0, latest_admission)
    else:
        return max(0.0, float(df["admissions"].median()))


def compute_trend_pred(df, target_end_date, last_date):
    """Fit OLS linear trend to last min(8, n) rows, project to target date."""
    n = len(df)
    trend_n = min(8, n)

    if trend_n < 4:
        return None

    trend_df = df.iloc[-trend_n:].reset_index(drop=True)
    x = np.arange(trend_n, dtype=float)
    y = trend_df["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)

    lag_days = (target_end_date - last_date).days
    target_week_index = (trend_n - 1) + lag_days / 7.0

    trend_pred = intercept + slope * target_week_index
    return max(0.0, float(trend_pred))


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        # Primary: scale transfer
        scale_pred = compute_scale_transfer(
            df, target_end_date, last_date, latest_admission
        )

        # For short lags, blend with additive seasonal + trend (parent mechanism)
        if lag_days <= 30:
            additive = compute_additive_seasonal(
                df, target_end_date, last_date, latest_admission
            )
            trend = compute_trend_pred(df, target_end_date, last_date)
            if trend is not None:
                additive_trend = 0.5 * additive + 0.5 * trend
            else:
                additive_trend = additive
            prediction = 0.5 * scale_pred + 0.5 * additive_trend
        else:
            prediction = scale_pred

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
