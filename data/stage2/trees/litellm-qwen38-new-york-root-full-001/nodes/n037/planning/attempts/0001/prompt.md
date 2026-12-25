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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 532.7142857142857, "summary": "Flu admissions are strongly seasonal with a ~52-week cycle. The value from the same calendar period in the prior year is a robust baseline for the target week, regardless of the observation lag. Thi | Seasonal naive forecast: annual analogue at same calendar week.\n\nMechanism: The value from the same calendar period in the prior year\n(target_end_date - 364 days, i.e., exactly 52 weeks) is used as "}, {"node_id": "n007", "status": "PASS", "mae": 374.51552933332425, "summary": "Influenza seasons share similar weekly shapes but differ in peak intensity. The ratio of the current season's level to last year's level at the same calendar point captures the inter-year intensity  | Ratio-adjusted seasonal forecast for weekly NY influenza hospital admissions.\n\nMechanism: The prior-year value at the target week is scaled by a ratio\nthat captures the inter-year intensity shift. T"}, {"node_id": "n017", "status": "PASS", "mae": 423.7200894906476, "summary": "For 14-day origins the parent estimates season intensity from one latest week. Smoothing the intensity ratio over the last up to 4 valid current/prior-year week pairs should reduce single-week noise | Fresh-lag multi-week intensity ratio forecast for weekly NY influenza hospital admissions.\n\nMechanism: Instead of using a single-week ratio (last observation / its prior-year counterpart),\nthis meth"}, {"node_id": "n037", "status": "PASS", "mae": 471.2629466335048, "summary": "For the 7 stale origins (161-203 day lag), the parent's fallback uses the raw prior-year target value with no intensity adjustment. Estimating the current season's peak intensity relative to the pri | Peak-ratio seasonal scaling for stale origins with fresh-lag multi-week intensity ratio.\n\nMechanism:\n- Fresh branch (days_to_target <= 84): Uses the parent's multi-week intensity ratio method.\n  For"}]
```

# Selected parent result

```json
{"mae": 471.2629466335048, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Peak-ratio seasonal scaling for stale origins with fresh-lag multi-week intensity ratio.

Mechanism:
- Fresh branch (days_to_target <= 84): Uses the parent's multi-week intensity ratio method.
  For each of the last 4 history rows, finds the prior-year counterpart and computes ratio.
  The smoothed (median) ratio is applied to the prior-year target value.

- Stale branch (days_to_target > 84): Uses peak-ratio seasonal scaling.
  a) Current season window: last 30 weeks of history (or all if fewer).
  b) Prior season window: the 30 weeks immediately before the current season window
     (i.e., roughly one year earlier). If fewer than 30 rows are available before the
     current window, uses whatever is available.
  c) intensity_ratio = current_peak / prior_peak, clipped to [0.2, 5.0].
  d) target_prior = nearest value within 7 days of target_end_date - 364d.
  e) prediction = intensity_ratio * target_prior.
  Fallbacks: if prior_peak is 0 or None, use target_prior directly.
  If target_prior is None, use last_observed_value.
  If current season window has fewer than 4 rows, fall back to persistence.

Applicability: Requires at least 2 years of history for prior-year matching in the fresh
branch. The stale branch requires at least 4 rows in the current season window and a
non-empty prior season window for the peak ratio; otherwise falls back gracefully.

Deviation: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_date_value(history_dates, history_values, target_date, tolerance_days=7):
    """Find the value in history closest to target_date within tolerance_days.
    Returns None if no match found."""
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = diffs[mask].idxmin()
        return float(history_values.loc[idx])
    return None


def write_prediction(prediction):
    """Clamp to nonnegative finite and write to output file."""
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_observed_value = float(history["admissions"].iloc[-1])

    days_to_target = (target_end_date - last_obs_date).days

    # Stale data branch: if last observation is more than 84 days before target
    if days_to_target > 84:
        n = len(history)

        # Current season window: last 30 weeks (or all if fewer)
        current_window_size = min(30, n)
        current_window = history.iloc[-current_window_size:]

        # Check if current season window has enough rows
        if len(current_window) < 4:
            # Fall back to persistence
            write_prediction(last_observed_value)
            return

        # Prior season window: 30 weeks immediately before the current season window
        prior_end = n - current_window_size
        prior_start = max(0, prior_end - 30)

        prior_window = history.iloc[prior_start:prior_end]

        if len(prior_window) < 1:
            # Not enough history for prior season window, fall back to persistence
            write_prediction(last_observed_value)
            return

        current_peak = float(current_window["admissions"].max())
        prior_peak = float(prior_window["admissions"].max())

        # Find target_prior: nearest value within 7 days of target_end_date - 364d
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = nearest_date_value(
            history["date"], history["admissions"], target_prior_date
        )

        if target_prior is None:
            # Fallback to last observed value
            write_prediction(last_observed_value)
            return

        if prior_peak > 0:
            intensity_ratio = current_peak / prior_peak
            intensity_ratio = float(np.clip(intensity_ratio, 0.2, 5.0))
            prediction = intensity_ratio * target_prior
        else:
            # prior_peak is 0, use target_prior directly
            prediction = target_prior

        write_prediction(prediction)
        return

    # Fresh branch: collect last up to 4 history rows
    n_recent = min(4, len(history))
    recent = history.iloc[-n_recent:]

    # For each recent row, find prior-year counterpart and compute ratio
    valid_ratios = []
    for i in range(len(recent)):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])
        prior_date = d - pd.Timedelta(days=364)
        prior_val = nearest_date_value(
            history["date"], history["admissions"], prior_date
        )
        if prior_val is not None and prior_val > 0:
            ratio_i = v / prior_val
            valid_ratios.append((d, ratio_i))

    # If no valid ratios, fall back to persistence
    if not valid_ratios:
        write_prediction(last_observed_value)
        return

    # Compute smoothed ratio
    if len(valid_ratios) >= 2:
        smoothed_ratio = float(np.median([r for _, r in valid_ratios]))
    else:
        smoothed_ratio = valid_ratios[-1][1]

    # Clip ratio to [0.1, 10]
    smoothed_ratio = float(np.clip(smoothed_ratio, 0.1, 10.0))

    # Find target_prior
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_date_value(
        history["date"], history["admissions"], target_prior_date
    )

    if target_prior is None:
        prediction = last_observed_value
    else:
        prediction = smoothed_ratio * target_prior

    write_prediction(prediction)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 374.51552933332425, "node_id": "n007"}, {"mae": 423.7200894906476, "node_id": "n017"}, {"mae": 471.2629466335048, "node_id": "n037"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
