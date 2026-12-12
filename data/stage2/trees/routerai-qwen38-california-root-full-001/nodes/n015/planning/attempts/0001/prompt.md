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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "Primary signal is the most recent observed level. Expected effect: short 14d forecast continues latest value; plausible for short_lag. Assumption: the last week is close to target week and no sudden | Latest observation persistence for weekly CA influenza hospital admissions.\n\nMechanism:\n- If the gap between the last observed date and target_end_date is <= 28 days,\n  output the last observed admi"}, {"node_id": "n006", "status": "PASS", "mae": 584.6957723266213, "summary": "The current season's intensity relative to the prior year at the same calendar position is a stable ratio that can scale the prior-year target-week value to predict the current target. Expected effe | Seasonal ratio scaling for weekly CA influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (last observation within 28 days of target_end_date):\n  Compute a seasonal intensity ratio by "}, {"node_id": "n015", "status": "PASS", "mae": 796.9620222780595, "summary": "The parent's ratio concept (scale prior-year target by current/prior intensity) is sound but its 3-week individual ratio is too noisy. Using a 12-week median for both numerator and denominator reduc | Aggregate seasonal ratio with 12-week window for weekly CA influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (last observation within 28 days of target_end_date):\n  1. Find the prio"}]
```

# Selected parent result

```json
{"mae": 796.9620222780595, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Aggregate seasonal ratio with 12-week window for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  1. Find the prior-year target-week value (target_end_date - 364 days, nearest obs within 14 days).
  2. Take up to 12 most recent observations as the "current" window.
  3. For each observation in that window, find its prior-year counterpart (364 days earlier, nearest obs within 14 days).
  4. Collect (current, prior) pairs where prior > 0.
  5. If at least 4 valid pairs: ratio = median(current_values) / median(prior_values), clamped to [0.1, 5.0].
     prediction = prior_year_target_value * ratio.
  6. If fewer than 4 valid pairs: fall back to persistence (last observed value).
- For long-lag origins (>28 days): use nearest prior-year same-week observation (within 7 days); if unavailable, use overall median.
- Fallback for empty history: prediction = 0.

Applicability: Best when the influenza season has a recognizable shape and the current season's
intensity relative to the prior year is a stable ratio. The 12-week median aggregation
reduces variance compared to using individual weekly ratios, providing a more stable
intensity estimate.

Deviation from parent: Instead of computing individual ratios for up to 3 recent weeks and
taking their median, this implementation aggregates the median of current values and the
median of prior values separately over a 12-week window, then computes the ratio from those
two medians. This reduces per-week noise by a factor of roughly sqrt(12) per side.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=14):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[min_diff_pos]), True
    return None, False


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: aggregate seasonal ratio with 12-week window
            # Step 1: Find prior-year target
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            target_prior, found_target = find_nearest_obs(
                df, prior_year_target, max_days=14
            )

            if found_target and target_prior is not None:
                # Step 2: Take up to 12 most recent observations
                window_size = min(12, n)
                window = df.iloc[-window_size:]

                # Step 3 & 4: For each obs in window, find prior-year counterpart
                current_values = []
                prior_values = []

                for i in range(window_size):
                    obs_date = window["date"].iloc[i]
                    obs_val = float(window["admissions"].iloc[i])

                    prior_ref = obs_date - pd.Timedelta(days=364)
                    ref_prior, found_ref = find_nearest_obs(df, prior_ref, max_days=14)

                    if found_ref and ref_prior is not None and ref_prior > 0:
                        current_values.append(obs_val)
                        prior_values.append(ref_prior)

                # Step 5: If at least 4 valid pairs, compute aggregate ratio
                if len(current_values) >= 4:
                    med_current = float(np.median(current_values))
                    med_prior = float(np.median(prior_values))
                    ratio = med_current / med_prior
                    ratio = max(0.1, min(5.0, ratio))
                    prediction = target_prior * ratio
                else:
                    # Step 6: Fewer than 4 valid pairs, fall back to persistence
                    prediction = last_value
            else:
                # Prior-year target not found, fall back to persistence
                prediction = last_value
        else:
            # Long lag: use prior-year same-week
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)

            if found and prior_val is not None:
                prediction = prior_val
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 516.0285714285715, "node_id": "n002"}, {"mae": 584.6957723266213, "node_id": "n006"}, {"mae": 796.9620222780595, "node_id": "n015"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
