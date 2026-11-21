"""
Forecasting program for weekly US influenza hospital admissions.
Improvement: Replaces the parent's hybrid Naive/Seasonal model with a
Trend-Adjusted Seasonal Forecast. This explicitly models inter-annual
structural trends by fitting a linear regression to annual seasonal
matches, while incorporating recent short-term momentum via a dampened
slope correction. This addresses the parent's weakness in handling
significant observation lags and varying seasonal magnitudes across years.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path


def main():
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    output_dir = Path("working")
    output_path = output_dir / "prediction.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = pd.read_csv(history_path)
        if df.empty:
            raise ValueError("History data is empty")

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        with task_path.open("r", encoding="utf-8") as f:
            task = json.load(f)

        target_date = pd.to_datetime(task["target_end_date"])
        target_doy = target_date.dayofyear
        target_year = target_date.year

        # Constraint: never use future observations
        valid = df[df["date"] <= target_date].copy()
        if valid.empty:
            prediction = 0.0
        else:
            # 1. Extract annual seasonal values (closest to target DOY within ±14 days)
            annual_matches = []
            for year in valid["date"].dt.year.unique():
                y_data = valid[valid["date"].dt.year == year]
                mask = (y_data["date"].dt.dayofyear - target_doy).abs() <= 14
                if mask.any():
                    closest_idx = (
                        (y_data.loc[mask]["date"].dt.dayofyear - target_doy)
                        .abs()
                        .idxmin()
                    )
                    row = y_data.loc[closest_idx]
                    annual_matches.append((int(year), float(row["admissions"])))

            annual_matches.sort(key=lambda x: x[0])
            years = np.array([x[0] for x in annual_matches])
            adms = np.array([x[1] for x in annual_matches])

            # 2. Compute baseline forecast
            baseline = None
            if len(annual_matches) >= 2:
                # Linear trend on annual seasonal values
                coeffs = np.polyfit(years, adms, 1)
                baseline = coeffs[0] * target_year + coeffs[1]
            else:
                # Fallback: Recency-weighted seasonal average
                matches = valid[(valid["date"].dt.dayofyear - target_doy).abs() <= 14]
                if not matches.empty:
                    ages = target_year - matches["date"].dt.year
                    doy_dists = (matches["date"].dt.dayofyear - target_doy).abs()
                    w = 1.0 / (1.0 + ages**2) * 1.0 / (1.0 + doy_dists**2)
                    baseline = np.average(matches["admissions"].values, weights=w)
                else:
                    baseline = float(valid.iloc[-1]["admissions"])

            # 3. Short-term momentum correction
            last_adm = float(valid.iloc[-1]["admissions"])
            last_date = valid.iloc[-1]["date"]
            lag_weeks = (target_date - last_date).days / 7.0

            correction = 0.0
            if lag_weeks <= 14.0:
                # Estimate weekly slope from last 4 observations
                recent = valid.tail(4).reset_index(drop=True)
                if len(recent) >= 2:
                    weeks = np.arange(len(recent))
                    recent_adms = recent["admissions"].values.astype(float)
                    slope, _ = np.polyfit(weeks, recent_adms, 1)
                    # Dampen correction based on lag to avoid over-extrapolation
                    dampener = max(0.0, 1.0 - lag_weeks / 14.0)
                    correction = slope * lag_weeks * dampener

            prediction = baseline + correction
            prediction = max(0.0, prediction)

            # Sanity check for finite value
            if not np.isfinite(prediction):
                prediction = float(last_adm)

    except Exception as e:
        print(f"Prediction failed: {e}")
        prediction = 0.0

    # Write result
    result = {"prediction": float(prediction)}
    output_path.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
