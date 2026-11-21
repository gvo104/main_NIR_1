# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n004. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6372.304875349644. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Forecasting program for weekly US influenza hospital admissions.
Improvement: Replaces the parent's Naive (Last Value) model with a
Seasonal Weighted Average model. This addresses the limitation of the
parent model when the last observation lags significantly behind the
target date (up to 203 days), as influenza exhibits strong seasonality.

Algorithm:
1. Filter history to exclude any observations dated after the target_end_date
   (compliance with "never use future observations").
2. If the last valid observation is within 3 weeks of the target date,
   use it directly (Naive forecast), as it captures the immediate trend.
3. If the lag is larger, calculate a weighted average of historical
   observations that match the target's day-of-year (seasonal match).
   - Weights prioritize closer day-of-year matches and more recent years.
4. Output a non-negative numeric prediction.
"""

import json
import pandas as pd
from pathlib import Path


def main():
    # File paths
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    output_dir = Path("working")
    output_path = output_dir / "prediction.json"

    # Prepare output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load history data
        df = pd.read_csv(history_path)
        if df.empty:
            raise ValueError("History data is empty")

        # Parse dates and sort chronologically
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        # Load task configuration
        with task_path.open("r", encoding="utf-8") as f:
            task = json.load(f)

        target_date = pd.to_datetime(task["target_end_date"])

        # CONSTRAINT: Never use future observations.
        # Filter dataframe to only include rows on or before the target date.
        valid_mask = df["date"] <= target_date
        valid_hist = df[valid_mask].copy()

        if valid_hist.empty:
            # Fallback if no historical data precedes the target
            prediction = 0.0
        else:
            # Identify the last usable observation
            last_row = valid_hist.iloc[-1]
            last_admissions = int(last_row["admissions"])
            last_date = last_row["date"]

            # Calculate lag in weeks
            lag_days = (target_date - last_date).days
            lag_weeks = lag_days / 7.0

            # Strategy: Hybrid of Naive and Seasonal Average
            # Threshold: 3 weeks (21 days).
            # If data is recent, it reflects current conditions better than
            # averaged historical data. If data is stale, seasonality is key.
            RECENT_THRESHOLD_WEEKS = 3.0

            if lag_weeks <= RECENT_THRESHOLD_WEEKS:
                prediction = float(last_admissions)
            else:
                # --- Seasonal Weighted Average ---
                target_doy = target_date.dayofyear

                # Calculate day-of-year difference for all valid history
                valid_hist["doy_diff"] = (
                    valid_hist["date"].dt.dayofyear - target_doy
                ).abs()

                # Select candidates within a 2-week window (14 days)
                candidates = valid_hist[valid_hist["doy_diff"] <= 14].copy()

                if candidates.empty:
                    # Fallback to Naive if no seasonal matches exist
                    prediction = float(last_admissions)
                else:
                    # Compute weights for candidates

                    # 1. Proximity Weight: Closer day-of-year match gets higher weight
                    # Inverse square function provides smooth decay
                    candidates["prox_w"] = 1.0 / (1.0 + (candidates["doy_diff"] ** 2))

                    # 2. Recency Weight: More recent years get higher weight
                    # Linear decay based on age in years (0 for current/recent, increasing for older)
                    candidates["age"] = target_date.year - candidates["date"].dt.year
                    candidates["rec_w"] = 1.0 / (1.0 + candidates["age"])

                    # Combined weight
                    candidates["final_w"] = candidates["prox_w"] * candidates["rec_w"]

                    # Calculate weighted mean
                    total_weight = candidates["final_w"].sum()
                    if total_weight > 0:
                        prediction = (
                            candidates["admissions"] * candidates["final_w"]
                        ).sum() / total_weight
                    else:
                        # Should not happen given positive weights, but safety fallback
                        prediction = float(last_admissions)

                # Cleanup temporary columns
                del valid_hist["doy_diff"]

    except Exception as e:
        # Robustness: Return 0 on unexpected errors to avoid crashing the evaluator
        print(f"Prediction failed: {e}")
        prediction = 0.0

    # Ensure output is a finite non-negative number
    prediction = max(0.0, prediction)

    # Write result
    # Keep float representation for numerical precision
    result = {"prediction": prediction}
    output_path.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
