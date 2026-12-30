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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 450.6, "summary": "Seasonal recurrence: admissions at a given calendar week repeat approximately year-over-year. Primary signal is the value at the same calendar position last year. Most reliable in long_lag where no  | Annual Analogue forecast for weekly Illinois influenza hospital admissions.\n\nMechanism: The forecast is the observed admissions value from the same calendar\nposition last year (target_end_date - 364"}, {"node_id": "n005", "status": "PASS", "mae": 278.88789115646256, "summary": "Fitting a linear trend to the last 4–6 weeks and extrapolating to target_end_date captures the momentum of flu season onset or decline better than flat persistence. During ramp-up (e.g., values risi | Linear trend extrapolation for short-lag, annual analogue for long-lag.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n- If lag_days <= 28: Take the last 6 observati"}, {"node_id": "n013", "status": "PASS", "mae": 226.25355102040817, "summary": "The seasonal analogue (admissions at the same calendar position last year) encodes the expected seasonal level that the parent discards entirely in short-lag mode. When the flu season is ramping up, | Seasonal-Anchored Trend for one-week-ahead forecasting of weekly Illinois\ninfluenza hospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n- If lag_days"}, {"node_id": "n028", "status": "PASS", "mae": 434.4784657183709, "summary": "When this year's flu season tracks last year's shape but at a different level, scaling last year's target-week value by the ratio of recent observations to their seasonal counterparts captures the l | Seasonal Ratio Scaling for one-week-ahead forecasting of weekly Illinois\ninfluenza hospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n- If lag_days "}]
```

# Selected parent result

```json
{"mae": 434.4784657183709, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for one-week-ahead forecasting of weekly Illinois
influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2 (short-lag):
  (1) For each of the last min(6, len(df)) observations, find the observation
      in history closest to (obs_date - 364 days) within ±14 days.
      Collect pairs (recent_val, seasonal_val) where seasonal_val > 0.
  (2) If at least 2 valid pairs exist and a seasonal analogue at the target
      is found: compute ratio = mean(recent_val / seasonal_val) for all valid
      pairs, then forecast = ratio * seasonal_at_target, clamped to max(0, ...).
  (3) If fewer than 2 valid pairs or no seasonal_at_target found:
      Fall back to parent's blend (0.6*trend + 0.4*seasonal, or pure trend
      if no seasonal analogue available).
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28 (long-lag): keep parent's annual analogue logic unchanged
  (±7 day, then ±14 day, then same-month prior-year median, then overall median).
- Fallback: if empty df, forecast = 0.0.

The ratio-based approach directly encodes "this year's season is at X% of last
year's level" and scales the seasonal target accordingly, rather than averaging
a low trend with a high seasonal value. This is expected to improve MAE during
onset/decline phases where the seasonal shape is preserved but amplitude differs.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, tolerance_days=14):
    """Find the observation in df closest to target_date within tolerance_days.
    Returns the admissions value as float, or None if no match found."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - target_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28 and len(df) >= 2:
            # Short-lag: try seasonal ratio scaling
            n = min(6, len(df))
            recent = df.iloc[-n:].reset_index(drop=True)

            # Collect pairs (recent_val, seasonal_val) where seasonal_val > 0
            pairs = []
            for i in range(n):
                obs_date = recent.iloc[i]["date"]
                obs_val = float(recent.iloc[i]["admissions"])
                anchor = obs_date - pd.Timedelta(days=364)
                seasonal_val = find_closest_obs(df, anchor, tolerance_days=14)
                if seasonal_val is not None and seasonal_val > 0:
                    pairs.append((obs_val, seasonal_val))

            # Find seasonal analogue at target
            target_anchor = target_end_date - pd.Timedelta(days=364)
            seasonal_at_target = find_closest_obs(df, target_anchor, tolerance_days=14)

            if len(pairs) >= 2 and seasonal_at_target is not None:
                # Compute ratio = mean(recent_val / seasonal_val)
                ratios = [r / s for r, s in pairs]
                ratio = float(np.mean(ratios))
                forecast = max(0.0, ratio * seasonal_at_target)
            else:
                # Fall back to parent's blend (0.6*trend + 0.4*seasonal)
                window = df.iloc[-n:].reset_index(drop=True)
                y = window["admissions"].values.astype(float)
                first_date = window.iloc[0]["date"]
                x = np.arange(n, dtype=float)

                try:
                    coeffs = np.polyfit(x, y, 1)
                    slope, intercept = coeffs
                    x_target = (target_end_date - first_date).days / 7.0
                    trend = slope * x_target + intercept
                    trend = max(0.0, float(trend))
                except Exception:
                    trend = max(0.0, float(df.iloc[-1]["admissions"]))

                if seasonal_at_target is not None:
                    forecast = 0.6 * trend + 0.4 * seasonal_at_target
                else:
                    forecast = trend

                forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic (parent's approach)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = (
                            float(df["admissions"].median()) if len(df) > 0 else 0.0
                        )

            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
