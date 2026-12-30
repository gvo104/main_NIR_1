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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 360.65487021755996, "summary": "For long_lag, current data are far before target; the previous year's same calendar window predicts November, scaled by latest current level relative to previous year's corresponding spring level. | Prior-year seasonal analogue with latest-level ratio for weekly Texas influenza\nhospital admissions forecasting.\n\nMechanism:\n- Find the previous year's value at the target calendar date (target_anch"}, {"node_id": "n008", "status": "PASS", "mae": 489.91122138624394, "summary": "When the current season is in a strong upswing or downdswing, the parent's single-ratio approach assumes the current-to-prior-year ratio is constant across the season, which fails during rapid chang | Trend-projected seasonal blend for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio)\n  as in the parent.\n- Fit"}, {"node_id": "n019", "status": "PASS", "mae": 479.3184941135167, "summary": "For origins with lag > 100 days, the ratio of current level to prior-year level is an unreliable predictor of the ratio at the target date because seasonal dynamics shift over months. Damping the ra | Damped ratio for long-lag seasonal prediction of weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio) as in the p"}]
```

# Selected parent result

```json
{"mae": 479.3184941135167, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Damped ratio for long-lag seasonal prediction of weekly Texas influenza hospital admissions.

Mechanism:
- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio) as in the parent.
- When lag_days > 100, the ratio of current level to prior-year level is unreliable because
  seasonal dynamics shift over months. Damp the ratio toward 1.0 using:
    damping_factor = max(0.3, 1.0 - 0.003 * lag_days)
    damped_ratio = 1.0 + (ratio - 1.0) * damping_factor
  This produces a more conservative prediction less sensitive to noise in a single comparison.
- When lag_days <= 100, use the undamped ratio (same as parent).
- Fit an OLS linear trend to the last min(8, n) rows and project to target date.
- If lag_days <= 30 and trend is available: blend 50/50 with seasonal prediction.
- If lag_days > 30: use seasonal prediction only.
- Fallbacks: if target_anchor is None, use median of rows near prior-year date; if that
  window is empty, use median of all admissions. Clip final prediction to 0.

Check trace (long_lag case):
  last_date=2024-04-27, latest=150, target_end=2024-11-16, lag=203 days
  target_anchor: nearest to 2023-11-16 -> 2023-11-18 (373)
  recent_anchor: nearest to 2023-04-27 -> 2023-04-29 (110)
  ratio = 150/110 ≈ 1.3636
  damping_factor = max(0.3, 1.0 - 0.003*203) = max(0.3, 0.391) = 0.391
  damped_ratio = 1.0 + 0.3636*0.391 ≈ 1.1422
  seasonal_pred = 373 * 1.1422 ≈ 426.0
  Since lag > 30, prediction = seasonal_pred ≈ 426.0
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


def compute_seasonal_pred(df, target_end_date, last_date, latest_admission, lag_days):
    """
    Compute the seasonal analogue prediction with damped ratio for long lags.
    """
    # Find target_anchor: nearest row to target_end_date - 365 (or 364/366)
    target_anchor = None
    for offset in (365, 364, 366):
        target_date = target_end_date - pd.Timedelta(days=offset)
        target_anchor = find_nearest_row(df, target_date, tolerance_days=7)
        if target_anchor is not None:
            break

    # Find recent_anchor: nearest row to last_date - 365 (or 364/366)
    recent_anchor = None
    for offset in (365, 364, 366):
        recent_date = last_date - pd.Timedelta(days=offset)
        recent_anchor = find_nearest_row(df, recent_date, tolerance_days=7)
        if recent_anchor is not None:
            break

    if target_anchor is not None and recent_anchor is not None:
        target_anchor_value = float(target_anchor["admissions"])
        recent_anchor_value = float(recent_anchor["admissions"])

        if recent_anchor_value > 0:
            ratio = latest_admission / recent_anchor_value
            if np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
                if lag_days > 100:
                    # Damp the ratio toward 1.0 for long lags
                    damping_factor = max(0.3, 1.0 - 0.003 * lag_days)
                    damped_ratio = 1.0 + (ratio - 1.0) * damping_factor
                    return target_anchor_value * damped_ratio
                else:
                    return target_anchor_value * ratio
            else:
                # Ratio out of bounds: use target_anchor directly
                return target_anchor_value
        else:
            # Zero denominator: use target_anchor directly
            return target_anchor_value
    elif target_anchor is not None:
        return float(target_anchor["admissions"])
    else:
        # No prior-year anchor found: use median of rows near the prior-year date
        ref_date = target_end_date - pd.Timedelta(days=365)
        window = df[
            (df["date"] >= ref_date - pd.Timedelta(days=28))
            & (df["date"] <= ref_date + pd.Timedelta(days=28))
        ]
        if not window.empty:
            return float(window["admissions"].median())
        else:
            return float(df["admissions"].median())


def compute_trend_pred(df, target_end_date, last_date):
    """
    Fit OLS linear trend to the last min(8, n) rows and project to target date.
    Returns None if fewer than 4 rows are available.
    """
    n = len(df)
    trend_n = min(8, n)

    if trend_n < 4:
        return None

    trend_df = df.iloc[-trend_n:].reset_index(drop=True)
    x = np.arange(trend_n, dtype=float)
    y = trend_df["admissions"].values.astype(float)

    # OLS linear fit: y = slope * x + intercept
    slope, intercept = np.polyfit(x, y, 1)

    # Target week index: the last row is at index trend_n - 1,
    # the target is lag_days/7 weeks beyond that.
    lag_days = (target_end_date - last_date).days
    target_week_index = (trend_n - 1) + lag_days / 7.0

    trend_pred = intercept + slope * target_week_index

    # Clip negative projections to 0
    if trend_pred < 0:
        trend_pred = 0.0

    return trend_pred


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
        lag_days = (target_end_date - last_date).days

        # Compute seasonal prediction (with damped ratio for long lags)
        seasonal_pred = compute_seasonal_pred(
            df, target_end_date, last_date, latest_admission, lag_days
        )

        # Compute trend prediction (may be None if insufficient data)
        trend_pred = compute_trend_pred(df, target_end_date, last_date)

        # Blend: use trend only when lag is short and trend is available
        if trend_pred is not None and lag_days <= 30:
            prediction = 0.5 * trend_pred + 0.5 * seasonal_pred
        else:
            prediction = seasonal_pred

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
