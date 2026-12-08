"""
Seasonal Naive (52-week calendar lag) for weekly US influenza hospital admissions.

Mechanism: The forecast for target_end_date is the observed admissions value
at the same calendar date 52 weeks (364 days) prior. This captures the dominant
seasonal level of flu admissions, which is the primary driver of weekly variation.

For long-lag origins (161-203 days), where the last observation is from a
completely different season (e.g., spring values used to predict fall targets),
the 52-week-prior value anchors to the correct seasonal level. For short-lag
origins, it provides a stable seasonal reference competitive with persistence.

Fallback hierarchy:
1. Exact match at target_end_date - 364 days
2. Nearest observation within ±14 days of seasonal date
3. Nearest observation within ±28 days of seasonal date
4. Mean of observations in same month ± 1 month as target_end_date (any year)
5. Overall mean of all admissions

Applicability: Best when the seasonal pattern is stable year-over-year, which is
the case for US influenza hospital admissions driven by annual flu season.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute seasonal date: exactly 52 weeks (364 days) before target
    seasonal_date = target_end_date - pd.Timedelta(days=364)

    # Step 1: Exact match at seasonal_date
    exact_mask = df["date"] == seasonal_date
    if exact_mask.any():
        prediction = float(df.loc[exact_mask, "admissions"].iloc[0])
    else:
        # Compute absolute date differences from seasonal_date
        date_diff = (df["date"] - seasonal_date).abs()

        # Step 2: Nearest within ±14 days
        within_14 = date_diff <= pd.Timedelta(days=14)
        if within_14.any():
            candidates = df[within_14]
            min_diff = (candidates["date"] - seasonal_date).abs().min()
            closest = candidates[(candidates["date"] - seasonal_date).abs() == min_diff]
            prediction = float(closest["admissions"].iloc[0])
        else:
            # Step 3: Nearest within ±28 days
            within_28 = date_diff <= pd.Timedelta(days=28)
            if within_28.any():
                candidates = df[within_28]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                prediction = float(closest["admissions"].iloc[0])
            else:
                # Step 4: Mean of observations in same month ± 1 month (any year)
                target_month = target_end_date.month
                valid_months = set()
                for dm in [-1, 0, 1]:
                    m = (target_month - 1 + dm) % 12 + 1
                    valid_months.add(m)

                month_mask = df["date"].dt.month.isin(valid_months)
                if month_mask.any():
                    prediction = float(df.loc[month_mask, "admissions"].mean())
                else:
                    # Step 5: Overall mean
                    prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].mean())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
