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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 6423.668027210884, "summary": "A linear trend fitted to the most recent up-to-8 observations captures the direction and rate of change. For short-lag origins during seasonal onset (w<=4 weeks), this extrapolates the rising trajec | Linear trend on recent 6-week window for weekly US influenza hospital admissions.\n\nMechanism:\n- Fit OLS linear trend to the last min(6, n) observations from history.csv.\n- Compute w = (target_end_da"}, {"node_id": "n008", "status": "PASS", "mae": 5441.986938775511, "summary": "The parent's full linear extrapolation overshoots during seasonal onset. A damped trend that decays the slope contribution geometrically with forecast horizon (phi=0.5) captures direction without ov | Damped trend for short-lag origins in weekly US influenza hospital admissions.\n\nMechanism:\n- Compute w = (target_end_date - last_obs_date).days / 7.0.\n- If n >= 2 and w <= 4: fit OLS on last min(6, "}, {"node_id": "n019", "status": "PASS", "mae": 4908.572869522461, "summary": "During seasonal onset the damped trend under-predicts because it cannot capture the convex acceleration of the flu curve. A seasonal-ratio component (last_value / last_year_same_week × last_year_tar | Seasonal-ratio blend for short-lag origins in weekly US influenza hospital admissions.\n\nMechanism:\n- Compute w = (target_end_date - last_obs_date).days / 7.0.\n- If n >= 2 and w <= 4:\n  (a) Damped tr"}, {"node_id": "n041", "status": "PASS", "mae": 5151.080237365188, "summary": "During rapid seasonal onset, weekly influenza admissions follow approximately exponential growth. A log-linear trend fitted to recent rising observations captures the convex acceleration that the pa | Exponential (log-linear) trend blend for short-lag origins in weekly US influenza\nhospital admissions.\n\nMechanism:\n- Compute w = (target_end_date - last_obs_date).days / 7.0.\n- If n >= 2 and w <= 4:"}]
```

# Selected parent result

```json
{"mae": 5151.080237365188, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Exponential (log-linear) trend blend for short-lag origins in weekly US influenza
hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4:
  (a) Exponential trend: Take the last min(6, n) observations. Filter to positive
      values. If >= 3 positive values remain, fit OLS log(y_i) = a + b*t_i where
      t_i = 0, 1, ..., m-1. Exponential prediction = exp(a + b*(m-1+w)).
      If fewer than 3 positive values, fall back to the damped linear trend
      (parent mechanism).
  (b) Seasonal ratio: find the row closest to (last_obs_date - 364 days) -> val_ref,
      and the row closest to (target_end_date - 364 days) -> val_target.
      If both exist and val_ref > 0: sr = (last_value / val_ref) * val_target.
      Otherwise: sr = trend_component (fallback).
  (c) prediction = 0.5 * trend_component + 0.5 * sr, clipped to >= 0.
- If n >= 2 and w > 4: use annual analogue (row closest to target_end_date - 364 days).
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Rationale: During rapid seasonal onset, weekly influenza admissions follow
approximately exponential growth. A log-linear trend fitted to recent rising
observations captures the convex acceleration that the parent's damped linear
trend systematically under-predicts. This reduces under-prediction bias on
short-lag origins during the rising phase of the season.

Deviation from plan: None. Implementation follows the planner direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]

    # Compute gap in weeks between last observation and target
    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)
        last_value = float(y[-1])

        # (a) Exponential (log-linear) trend
        positive_mask = y > 0
        y_pos = y[positive_mask]
        x_pos = x[positive_mask]
        m_pos = len(y_pos)

        if m_pos >= 3:
            # Fit OLS: log(y_i) = a + b * t_i
            log_y = np.log(y_pos)
            x_mean = x_pos.mean()
            ly_mean = log_y.mean()
            ss_xx = np.sum((x_pos - x_mean) ** 2)
            ss_xy = np.sum((x_pos - x_mean) * (log_y - ly_mean))

            if ss_xx > 0:
                b = ss_xy / ss_xx
                a = ly_mean - b * x_mean
                # Prediction at time m_pos - 1 + w (extrapolate w weeks beyond last positive obs)
                # Note: we use the index of the last positive observation in the original x
                last_pos_idx = x_pos[-1]
                pred_time = last_pos_idx + w
                trend_component = np.exp(a + b * pred_time)
                trend_component = max(0.0, float(trend_component))
            else:
                # Degenerate case (shouldn't happen with m_pos >= 3 and distinct x)
                trend_component = max(0.0, last_value)
        else:
            # Fallback: parent's damped linear trend
            x_mean = x.mean()
            y_mean = y.mean()
            ss_xx = np.sum((x - x_mean) ** 2)
            ss_xy = np.sum((x - x_mean) * (y - y_mean))

            if ss_xx > 0:
                b = ss_xy / ss_xx
            else:
                b = 0.0

            phi = 0.5
            damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)
            trend_component = last_value + b * damped_sum
            trend_component = max(0.0, trend_component)

        # (b) Seasonal ratio
        ref_date = last_obs_date - pd.Timedelta(days=364)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)

        ref_idx = (df["date"] - ref_date).abs().idxmin()
        target_analogue_idx = (df["date"] - target_analogue_date).abs().idxmin()

        val_ref = float(df["admissions"].iloc[ref_idx])
        val_target = float(df["admissions"].iloc[target_analogue_idx])

        if val_ref > 0:
            sr = (last_value / val_ref) * val_target
        else:
            sr = trend_component  # fallback

        sr = max(0.0, sr)

        # (c) Blend
        prediction = 0.5 * trend_component + 0.5 * sr
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Annual analogue fallback: find row closest to target_end_date - 364 days
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()
        prediction = float(df["admissions"].iloc[idx])

    elif n == 1:
        # Naive fallback: single observation
        prediction = float(df["admissions"].iloc[0])

    else:
        # No data available
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
