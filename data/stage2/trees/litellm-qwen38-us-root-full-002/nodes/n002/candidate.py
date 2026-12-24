"""
Annual analogue: same Saturday 52 weeks prior.

Mechanism: Compute analogue_date = target_end_date - 364 days (exactly 52 weeks,
preserving day-of-week). Find the row in history.csv whose date equals
analogue_date. prediction = that row's admissions.

Fallbacks (in order):
1. Exact date match on analogue_date.
2. Closest date within ±7 days of analogue_date.
3. Median of rows whose dates fall in the same calendar month ±1 month of the
   previous year (target_end_date.year - 1).
4. Median of the last 52 rows in history.

Applicability: Most useful for long-lag origins where no recent data exists
near the target. For short-lag origins, provides a seasonal reference that
may differ from the current season's amplitude.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute analogue date: 364 days before target (52 weeks, same day of week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    prediction = None

    # Fallback 1: Exact match on analogue_date
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        prediction = float(exact.iloc[0]["admissions"])
    else:
        # Fallback 2: Closest date within ±7 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=7)
        candidates = df[mask]
        if len(candidates) > 0:
            closest_idx = date_diffs[mask].idxmin()
            prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback 3: Median of rows in same calendar month ±1 month of previous year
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
                # Fallback 4: Median of last 52 rows
                last52 = df.tail(52)
                prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
