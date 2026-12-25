

```python
"""
Long-lag multi-year 52-week analogue median with short-lag YoY seasonal scaling.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin): Use YoY seasonal scaling (same as parent).
- If lag > 28 (long-lag origin):
    1. For k=1,2,3: compute analogue = target_end_date - 364*k days.
       If analogue < df.date.min(), stop.
       Find rows with abs(date - analogue) <= 7 days; if none, widen to <= 14 days.
       If any finite rows remain, append their admissions median to candidates.
    2. If candidates is nonempty, prediction = median(candidates).
    3. Otherwise fall back to parent long-lag logic:
       - median of rows within 21 days of target-364 days
       - then 35 days
       - then prev-year same-month ±1 month
       - then last-52 median
       - then 0

Rationale: For long-lag origins where the last observation is far from the target,
a single-year analogue can be distorted by an atypical season. Taking the median
of same-date analogues from all available previous years gives a more stable
seasonal level, expected to reduce long-lag MAE when multiple years exist in history.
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


def ols_fallback(df, target_end_date):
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


def long_lag_fallback(df, target_end_date):
    """Parent long-lag fallback: seasonal window median around target-364."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    date_diffs = (df["date"] - analogue_date).abs()
    mask_21 = date_diffs <= pd.Timedelta(days=21)
    candidates_21 = df[mask_21]

    if len(candidates_21) >= 1:
        return float(candidates_21["admissions"].median())

    mask_35 = date_diffs <= pd.Timedelta(days=35)
    candidates_35 = df[mask_35]

    if len(candidates_35) >= 1:
        return float(candidates_35["admissions"].median())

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
        return float(candidates3["admissions"].median())

    last52 = df.tail(52)
    return float(last52["admissions"].median())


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
        # Short-lag: YoY seasonal scaling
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
            prediction = ols_fallback(df, target_end_date)
        else:
            prediction = last_adm * target_val / last_val
            prediction = max(0.0, prediction)
            if not np.isfinite(prediction):
                prediction = ols_fallback(df, target_end_date)
    else:
        # Long-lag: multi-year 52-week analogue median
        candidates = []
        min_date = df["date"].min()

        for k in range(1, 4):
            analogue = target_end_date - pd.Timedelta(days=364 * k)
            if analogue < min_date:
                break

            # Try 7-day window first
            date_diffs = (df["date"] - analogue).abs()
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            rows_7 = df[mask_7]

            if len(rows_7) > 0:
                med = float(rows_7["admissions"].median())
                if np.isfinite(med):
                    candidates.append(med)
            else:
                # Widen to 14-day window
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                rows_14 = df[mask_14]
                if len(rows_14) > 0:
                    med = float(rows_14["admissions"].median())
                    if np.isfinite(med):
                        candidates.append(med)

        if len(candidates) > 0:
            prediction = float(np.median(candidates))
        else:
            # Fall back to parent long-lag logic
            prediction = long_lag_fallback(df, target_end_date)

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