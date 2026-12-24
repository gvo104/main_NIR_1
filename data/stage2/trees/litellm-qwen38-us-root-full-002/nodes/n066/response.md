

```python
"""
Short-lag average of YoY seasonal scale and six-week OLS trend.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
    1. Compute S (YoY seasonal scale):
       a. target_analogue = target_end_date - 364 days
       b. last_analogue = last_date - 364 days
       c. Look up each analogue date (exact match or nearest within 14 days)
       d. If either value missing/nonfinite or last_val <= 0, set S = T (OLS)
       e. Otherwise S = last_adm * target_val / last_val, clipped >= 0
    2. Compute T (OLS trend on last up-to-6 rows):
       a. x = days from first of those rows, target_x = days to target_end_date
       b. If fewer than 3 rows, T = persistence (last_adm)
       c. Clip >= 0, replace nonfinite with persistence
    3. Final = (S + T) / 2 if both finite, else the finite one, else last_adm.
- If lag > 28 (long-lag origin): use the parent's seasonal window median
  around the annual analogue date (±21 days, widen to ±35, same-month±1 prev
  year, last-52 median, or 0).

Rationale: For short-lag origins, the YoY ratio captures seasonal acceleration
but can be displaced from the current trajectory. Averaging it with the
six-week OLS trend bounds the forecast to recently observed levels, reducing
MAE when the seasonal ratio and recent trend disagree.
"""

import json
import os
import numpy as np
import pandas as pd


def lookup_analogue_value(df, target_date):
    """Look up admissions for a given date in df.
    - If one or more rows have the exact date, return their median.
    - Otherwise, find the nearest row within 14 calendar days (ties broken by earliest date).
    - Return None if no suitable row found.
    """
    exact_mask = df["date"] == target_date
    exact_rows = df[exact_mask]
    if len(exact_rows) > 0:
        val = exact_rows["admissions"].median()
        if np.isfinite(val):
            return float(val)

    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=14)
    candidates = df[mask]
    if len(candidates) == 0:
        return None

    min_diff = (candidates["date"] - target_date).abs().min()
    tied = candidates[(candidates["date"] - target_date).abs() == min_diff]
    best = tied.loc[tied["date"].idxmin()]
    val = float(best["admissions"])
    if np.isfinite(val):
        return val
    return None


def ols_trend(df, target_end_date):
    """OLS trend on last up-to-6 rows, or persistence if < 3 rows."""
    n = min(6, len(df))
    if n < 3:
        return float(df.iloc[-1]["admissions"])

    recent = df.tail(n).reset_index(drop=True)
    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    target_x = float((target_end_date - first_date).days)

    prediction = intercept + slope * target_x
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = float(df.iloc[-1]["admissions"])
    return prediction


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_observed_date = df.iloc[-1]["date"]
    last_adm = float(df.iloc[-1]["admissions"])
    lag = (target_end_date - last_observed_date).days

    if lag <= 28:
        # Short-lag: average of YoY scale and OLS trend

        # Compute T (OLS trend) first since S may fall back to it
        T = ols_trend(df, target_end_date)

        # Compute S (YoY seasonal scale)
        target_analogue = target_end_date - pd.Timedelta(days=364)
        last_analogue = last_observed_date - pd.Timedelta(days=364)

        target_val = lookup_analogue_value(df, target_analogue)
        last_val = lookup_analogue_value(df, last_analogue)

        if (
            target_val is None
            or last_val is None
            or not np.isfinite(target_val)
            or not np.isfinite(last_val)
            or last_val <= 0
        ):
            # S falls back to T
            S = T
        else:
            S = last_adm * target_val / last_val
            S = max(0.0, S)
            if not np.isfinite(S):
                S = T

        # Combine: average if both finite, else the finite one, else last_adm
        if np.isfinite(S) and np.isfinite(T):
            prediction = (S + T) / 2.0
        elif np.isfinite(S):
            prediction = S
        elif np.isfinite(T):
            prediction = T
        else:
            prediction = last_adm
    else:
        # Long-lag: seasonal window median (parent logic unchanged)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        candidates_21 = df[mask_21]

        if len(candidates_21) >= 1:
            prediction = float(candidates_21["admissions"].median())
        else:
            mask_35 = date_diffs <= pd.Timedelta(days=35)
            candidates_35 = df[mask_35]

            if len(candidates_35) >= 1:
                prediction = float(candidates_35["admissions"].median())
            else:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                months_in_range = set()
                for offset in [-1, 0, 1]:
                    m = (target_month + offset - 1) % 12 + 1
                    months_in_range.add(m)

                mask3 = (df["date"].dt.month.isin(months_in_range)) & (
                    df["date"].dt.year == prev_year
                )
                candidates3 = df[mask3]

                if len(candidates3) > 0:
                    prediction = float(candidates3["admissions"].median())
                else:
                    last52 = df.tail(52)
                    prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df.iloc[-1]["admissions"])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```