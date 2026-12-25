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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 6423.668027210884, "summary": "A linear trend fitted to the most recent up-to-8 observations captures the direction and rate of change. For short-lag origins during seasonal onset (w<=4 weeks), this extrapolates the rising trajec | Linear trend on recent 6-week window for weekly US influenza hospital admissions.\n\nMechanism:\n- Fit OLS linear trend to the last min(6, n) observations from history.csv.\n- Compute w = (target_end_da"}, {"node_id": "n008", "status": "PASS", "mae": 5441.986938775511, "summary": "The parent's full linear extrapolation overshoots during seasonal onset. A damped trend that decays the slope contribution geometrically with forecast horizon (phi=0.5) captures direction without ov | Damped trend for short-lag origins in weekly US influenza hospital admissions.\n\nMechanism:\n- Compute w = (target_end_date - last_obs_date).days / 7.0.\n- If n >= 2 and w <= 4: fit OLS on last min(6, "}, {"node_id": "n018", "status": "PASS", "mae": 5449.5202721088435, "summary": "A single annual analogue point is noisy; averaging the 3 nearest weekly observations to target_end_date - 364 days reduces variance in long-lag predictions (7 of 35 origins) without introducing bias | Multi-week annual analogue for long-lag origins in weekly US influenza hospital admissions.\n\nMechanism:\n- Compute w = (target_end_date - last_obs_date).days / 7.0.\n- If n >= 2 and w <= 4: fit OLS on"}, {"node_id": "n038", "status": "PASS", "mae": 4813.448597958339, "summary": "For w<=4, the 14-day lead can use both recent momentum and prior-year seasonal shape. A 50/50 ensemble of the parent damped trend and a previous-year target scaled by current/previous-year ratio sho | Short-lag damped-trend/seasonal-ratio ensemble for weekly US influenza hospital admissions.\n\nMechanism:\n- Compute w = (target_end_date - last_obs_date).days / 7.0.\n- If n >= 2 and w <= 4:\n  1. Dampe"}]
```

# Selected parent result

```json
{"mae": 4813.448597958339, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Short-lag damped-trend/seasonal-ratio ensemble for weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4:
  1. Damped trend: OLS slope on last min(6, n) observations, phi=0.5,
     damped_sum = phi*(1-phi**w)/(1-phi), trend = max(0, last_value + slope*damped_sum).
  2. Seasonal ratio: ta = target_end_date - 364 days, cp = last_date - 364 days.
     Find closest rows to ta and cp. If both exist within 7 days and prior_value > 0,
     ratio = last_value/prior_value clipped to [0.25, 4],
     seasonal = max(0, target_value * ratio).
     prediction = 0.5*trend + 0.5*seasonal.
  3. If seasonal conditions not met, prediction = trend.
- If n >= 2 and w > 4: multi-week annual analogue (closest row to target_end_date - 364
  days plus one adjacent before and after, unweighted mean).
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Deviation from parent: The parent's short-lag branch uses only the damped trend.
This implementation adds a 50/50 ensemble with a previous-year seasonal target scaled
by the current/previous-year ratio when prior-year dates are available and the ratio
is not extreme, which should improve accuracy when seasonal patterns are present.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]

    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        # Damped trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        b = ss_xy / ss_xx

        phi = 0.5
        damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

        last_value = float(y[-1])
        trend = max(0.0, last_value + b * damped_sum)

        # Seasonal ratio component
        ta = target_end_date - pd.Timedelta(days=364)
        cp = last_obs_date - pd.Timedelta(days=364)

        # Find closest row to ta (target's prior-year date)
        idx_ta = (df["date"] - ta).abs().idxmin()
        ta_date = df["date"].iloc[idx_ta]
        ta_value = float(df["admissions"].iloc[idx_ta])

        # Find closest row to cp (last obs's prior-year date)
        idx_cp = (df["date"] - cp).abs().idxmin()
        cp_date = df["date"].iloc[idx_cp]
        cp_value = float(df["admissions"].iloc[idx_cp])

        # Check both are within 7 days of their target dates
        ta_diff = abs((ta_date - ta).days)
        cp_diff = abs((cp_date - cp).days)

        if ta_diff <= 7 and cp_diff <= 7 and cp_value > 0:
            ratio = last_value / cp_value
            ratio = max(0.25, min(4.0, ratio))
            seasonal = max(0.0, ta_value * ratio)
            prediction = 0.5 * trend + 0.5 * seasonal
        else:
            prediction = trend

    elif n >= 2 and w > 4:
        # Multi-week annual analogue: closest row to target_end_date - 364 days
        # plus one adjacent before and after
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()

        lo = max(0, idx - 1)
        hi = min(n - 1, idx + 1)
        window = df["admissions"].iloc[lo : hi + 1].values.astype(float)
        prediction = float(np.mean(window))
        prediction = max(0.0, prediction)

    elif n == 1:
        prediction = float(df["admissions"].iloc[0])

    else:
        prediction = 0.0

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
