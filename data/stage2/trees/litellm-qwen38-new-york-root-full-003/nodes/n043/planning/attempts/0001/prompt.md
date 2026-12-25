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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 647.3364758725718, "summary": "A parametric seasonal curve (two Fourier harmonics) captures the annual shape and predicts any target date regardless of data gap; robust across both lag regimes. | Two-Harmonic Seasonal Sinusoid for weekly NY influenza hospital admissions.\n\nMechanism: Fit a parametric seasonal curve using Fourier harmonics via least squares.\n- >= 100 rows: two harmonics (5 par"}, {"node_id": "n009", "status": "PASS", "mae": 532.7142857142857, "summary": "For long-lag origins (7 of 35, gaps 161-203 days), the target falls in peak flu season while the last observation is in late spring. A fitted sinusoid averages amplitude over all years in the traini | Empirical Seasonal Analogue for weekly NY influenza hospital admissions.\n\nMechanism: For long-lag origins where the target falls in peak flu season but\nthe last observation is in late spring, the ac"}, {"node_id": "n020", "status": "PASS", "mae": 349.74285714285713, "summary": "The parent's 532.71 MAE is inflated because it applies the empirical seasonal analogue to all 35 origins, including the 28 short-lag (14-day) origins where the last observation is a far better predi | Lag-aware dispatch: persistence for short-lag, analogue for long-lag.\n\nMechanism:\n1. Compute lag_days = (target_end_date - last_obs_date).days\n2. If lag_days <= 28: prediction = last observed admiss"}, {"node_id": "n043", "status": "PASS", "mae": 361.62857142857143, "summary": "For the 7 161-203 day origins, the target is autumn peak while the latest observations are late spring. Parent's analogue uses only the nearest prior-year target week and discards the current-year s | Long-lag spring-scaled prior-year analogue for weekly NY influenza hospital admissions.\n\nMechanism:\n1. Parse task.json for target_end_date and history.csv for observations.\n2. Compute lag_days = (ta"}]
```

# Selected parent result

```json
{"mae": 361.62857142857143, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Long-lag spring-scaled prior-year analogue for weekly NY influenza hospital admissions.

Mechanism:
1. Parse task.json for target_end_date and history.csv for observations.
2. Compute lag_days = (target_end_date - last_obs_date).days
3. If lag_days <= 28: prediction = last observed admissions (persistence)
4. If lag_days > 28: use spring-scaled prior-year analogue:
   a. Find base: nearest history date to (target_end_date - 364 days) within 21 days
   b. If base exists, find prior_y: nearest history date to (last_date - 364 days) within 28 days
   c. If prior_y > 0: compute shrunk interannual spring scale
      raw = last_y / prior_y; r = 1 + 0.5*(raw - 1); r clipped to [0.5, 2.0]
      pred = base * r
   d. If prior_y missing or zero: pred = base (unscaled)
   e. If no base: fall back to sinusoid
5. Clip to max(0, pred)

Rationale: For origins with 161-203 day lags (target is autumn peak, latest obs is late spring),
the current year's spring level may differ from prior year's spring level. By computing the
ratio of current spring to prior spring and applying a shrunk version of that ratio to the
prior year's autumn analogue, we capture the interannual level shift that the parent's
unscaled analogue ignores.

Deviation from parent: Only the lag_days > 28 branch is modified. The parent used the raw
prior-year target analogue without scaling. This version applies a capped interannual spring
scale to account for level shifts between seasons.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, y, target_end_date, n):
    """Sinusoid method used as fallback when no close analogue exists."""
    doy = dates.dt.dayofyear.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
                np.sin(4 * np.pi * doy / 365.25),
                np.cos(4 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
                np.sin(4 * np.pi * target_doy / 365.25),
                np.cos(4 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    elif n >= 52:
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    else:
        # For very short histories, use nearest observation to same week last year
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def find_nearest_date(dates, target_date, max_days):
    """Find the index of the date in `dates` closest to `target_date` within `max_days`.
    Ties choose the earlier date. Returns index or None if not found."""
    diffs = (dates - target_date).dt.days.values
    abs_diffs = np.abs(diffs)
    min_abs = float(np.min(abs_diffs))
    if min_abs > max_days:
        return None
    # Find all indices with minimum absolute difference
    candidates = np.where(abs_diffs == min_abs)[0]
    if len(candidates) > 1:
        # Choose the earlier date among ties
        candidate_dates = dates.iloc[candidates]
        earliest_pos = int(np.argmin(candidate_dates.values))
        return int(candidates[earliest_pos])
    return int(candidates[0])


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        # Compute lag: days from last observation to target_end_date
        last_obs_date = df["date"].iloc[-1]
        last_y = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: use persistence (last observed value)
            pred = last_y
        else:
            # Long-lag: spring-scaled prior-year analogue
            # Step a: Find base (nearest to target_end_date - 364 days within 21 days)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            base_idx = find_nearest_date(df["date"], target_last_year, 21)

            if base_idx is not None:
                base = float(df["admissions"].iloc[base_idx])

                # Step b: Find prior_y (nearest to last_date - 364 days within 28 days)
                prior_date = last_obs_date - pd.Timedelta(days=364)
                prior_idx = find_nearest_date(df["date"], prior_date, 28)

                if prior_idx is not None:
                    prior_y = float(df["admissions"].iloc[prior_idx])
                    if prior_y > 0:
                        # Step c: Compute shrunk interannual spring scale
                        raw = last_y / prior_y
                        r = 1.0 + 0.5 * (raw - 1.0)
                        r = min(max(r, 0.5), 2.0)
                        pred = base * r
                    else:
                        # prior_y is zero: unscaled base
                        pred = base
                else:
                    # No prior_y found: unscaled base
                    pred = base
            else:
                # No base found: fall back to sinusoid
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```
