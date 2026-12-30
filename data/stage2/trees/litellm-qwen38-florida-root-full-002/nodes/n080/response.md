

```python
"""
Short-gap persistence restore for one-week-ahead Florida influenza
hospital admission forecasting.

Mechanism:
- Read ./input/task.json for target_end_date and ./input/history.csv for
  historical admissions.
- Sort history by date; let last_date be the maximum date.
- gap = (target_end_date - last_date).days
- If gap <= 28: prediction = admissions at last_date (last-value
  persistence). If that value is nonfinite, use the mean of finite
  admissions.
- If gap > 28: seasonal branch. Compute M = target month, W = ceil(day/7).
  Select rows with month==M and wom==W; keep the maximum year present and
  mean those finite admissions. If no rows, use the closest row to
  target_end_date - 364 days within +/-14 days. If none, use overall mean
  of finite admissions.
- Ensure prediction is finite and nonnegative.

Deviation from parent: The short-gap branch (gap <= 28) now uses simple
last-value persistence instead of the parent's 3-week exponentially weighted
average. Rationale: 28/35 validation origins have a 14-day lag, and ancestor
n008 with last-value persistence scored 403.29 vs. parent's 504.53 with
3-week EWMA. The EWMA smoothing introduces bias when the latest observation
is the strongest one-week-ahead signal.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Ensure admissions column is numeric (coerce non-numeric to NaN)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Check if any finite admissions exist
    if not df["admissions"].apply(lambda x: x is not None and math.isfinite(x)).any():
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # Compute gap between last observation and target end date
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap <= 28:
        # Last-value persistence
        last_val = df["admissions"].iloc[-1]
        if pd.notna(last_val) and math.isfinite(last_val):
            prediction = float(last_val)
        else:
            # Use mean of finite admissions
            finite_vals = df["admissions"].dropna()
            finite_vals = finite_vals[finite_vals.apply(math.isfinite)]
            if len(finite_vals) > 0:
                prediction = float(finite_vals.mean())
            else:
                prediction = 0.0
    else:
        # Seasonal branch: same-period-last-year signal
        M = target_end_date.month
        W = week_of_month(target_end_date.day)

        # Add month and week-of-month columns
        df["month"] = df["date"].dt.month
        df["dom"] = df["date"].dt.day
        df["wom"] = df["dom"].apply(week_of_month)

        # Find all rows matching target month and week-of-month
        matches = df[(df["month"] == M) & (df["wom"] == W)]

        if len(matches) > 0:
            # Filter to keep only rows from the maximum year present in matches
            max_year = matches["date"].dt.year.max()
            recent_matches = matches[matches["date"].dt.year == max_year]

            if len(recent_matches) > 0:
                # Mean of finite admissions in recent_matches
                fm = recent_matches["admissions"].dropna()
                fm = fm[fm.apply(math.isfinite)]
                if len(fm) > 0:
                    prediction = float(fm.mean())
                else:
                    # Fall through to closest-to-364-days logic
                    annual_date = target_end_date - pd.Timedelta(days=364)
                    candidates = df[
                        (df["date"] >= annual_date - pd.Timedelta(days=14))
                        & (df["date"] <= annual_date + pd.Timedelta(days=14))
                    ]
                    if len(candidates) > 0:
                        closest_idx = (candidates["date"] - annual_date).abs().idxmin()
                        cv = df.loc[closest_idx, "admissions"]
                        if pd.notna(cv) and math.isfinite(cv):
                            prediction = float(cv)
                        else:
                            prediction = float(df["admissions"].dropna().mean())
                    else:
                        prediction = float(df["admissions"].dropna().mean())
            else:
                # Guard: fall through to closest-to-364-days
                annual_date = target_end_date - pd.Timedelta(days=364)
                candidates = df[
                    (df["date"] >= annual_date - pd.Timedelta(days=14))
                    & (df["date"] <= annual_date + pd.Timedelta(days=14))
                ]
                if len(candidates) > 0:
                    closest_idx = (candidates["date"] - annual_date).abs().idxmin()
                    cv = df.loc[closest_idx, "admissions"]
                    if pd.notna(cv) and math.isfinite(cv):
                        prediction = float(cv)
                    else:
                        prediction = float(df["admissions"].dropna().mean())
                else:
                    prediction = float(df["admissions"].dropna().mean())
        else:
            # No matches at all: closest to 364 days
            annual_date = target_end_date - pd.Timedelta(days=364)
            candidates = df[
                (df["date"] >= annual_date - pd.Timedelta(days=14))
                & (df["date"] <= annual_date + pd.Timedelta(days=14))
            ]
            if len(candidates) > 0:
                closest_idx = (candidates["date"] - annual_date).abs().idxmin()
                cv = df.loc[closest_idx, "admissions"]
                if pd.notna(cv) and math.isfinite(cv):
                    prediction = float(cv)
                else:
                    prediction = float(df["admissions"].dropna().mean())
            else:
                prediction = float(df["admissions"].dropna().mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        finite_vals = df["admissions"].dropna()
        finite_vals = finite_vals[finite_vals.apply(math.isfinite)]
        if len(finite_vals) > 0:
            prediction = float(finite_vals.mean())
        else:
            prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```