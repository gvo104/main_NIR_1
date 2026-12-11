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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 896.8571428571429, "summary": "Primary signal is the admission count nearest target_end-364 days. Expected effect: high winter forecast when target is Nov/Dec and recent data are old; plausible for long_lag and acceptable short_l | Same-week prior-year analogue forecast for weekly CA influenza hospital admissions.\n\nMechanism: Compute candidate date = target_end_date - 364 days. Find the\nobservation nearest to that candidate da"}, {"node_id": "n005", "status": "PASS", "mae": 516.0457142857142, "summary": "For the 7 long-lag origins, the parent uses a single prior-year week which is a noisy point estimate of the seasonal level. Averaging all prior-year observations within ±14 days of the target-minus- | Multi-week prior-year window for long-lag seasonal estimate.\n\nMechanism:\n1. Compute gap_days = (target_end_date - last_observation_date).days.\n2. If gap_days <= 28: use persistence (last observation"}, {"node_id": "n012", "status": "PASS", "mae": 642.4666666666666, "summary": "A 4-week exponentially weighted average (half-life ≈ 2 weeks) of the most recent observations will reduce single-week noise while tracking the current level, lowering MAE on the 28 short-lag origins | Exponentially weighted recent average for short-lag origins.\n\nMechanism:\n1. Read history.csv and task.json.\n2. Compute gap_days = (target_end_date - last_obs_date).days.\n3. If gap_days <= 28: take t"}, {"node_id": "n026", "status": "PASS", "mae": 516.0457142857142, "summary": "The 4-week EWA (half-life ~2 weeks) biases the forecast toward older weeks at different seasonal levels. Persistence (last observation only) scored 525.77 (n000) versus 642.47 (n012) overall, indica | Revert short-lag to persistence.\n\nMechanism:\n1. Read history.csv and task.json.\n2. Compute gap_days = (target_end_date - last_obs_date).days.\n3. If gap_days <= 28: prediction = last observation valu"}]
```

# Selected parent result

```json
{"mae": 516.0457142857142, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Revert short-lag to persistence.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28: prediction = last observation value (pure persistence).
   The rationale is that on short-lag origins (28 of 35 total), the last
   observation is at most 28 days stale and already reflects the current
   trajectory. Smoothing with older weeks (as in the 4-week EWA parent)
   biases the forecast toward different seasonal levels and adds error.
4. If gap_days > 28: use prior-year seasonal signal.
   - cand = target_end_date - 364 days
   - Find all observations within ±14 days of cand; take their mean.
   - If none within ±14, widen to ±28 days.
   - If still none, use overall median of all observations.
5. Fallback for empty history: prediction = 0.
6. Clamp to [0, inf). Write {"prediction": value} to ./working/prediction.json.

Applicability:
- Short-lag origins (gap <= 28 days): persistence is optimal because the
  last observation is fresh and the EWA's weight on older weeks pulls the
  estimate away from the most current level during volatile seasonal
  transitions. Ancestor n000 (pure persistence, MAE 525.77) outperformed
  n012 (4-week EWA, MAE 642.47) by 117 points overall.
- Long-lag origins (gap > 28 days): recent data is stale, so we rely on
  the prior-year seasonal signal via a ±14-day window mean.

Deviation from parent: The parent uses an exponentially weighted average of
the last 4 observations for short-lag origins. This version reverts to pure
persistence (last observation only) for short-lag origins, as directed by
the planner hypothesis.

Check trace:
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09
- gap_days = 14 <= 28, so short-lag branch is taken
- prediction = 142 (the last observation value)
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: pure persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: prior-year window mean
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±14 days of cand
            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                # Fallback 1: widen to ±28 days
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"ancestor_id": "n005", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
