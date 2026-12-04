

```python
"""
Forecasting program for weekly US influenza hospital admissions.
Improvement: Replaces the parent's threshold-based hybrid model with a 
continuous Gaussian Kernel Seasonal Averager. This eliminates the 
discontinuity at the 'recent/stale' boundary and leverages all available 
historical data through smooth temporal and seasonal weighting. 
Key enhancements:
1. Uses a 2D Gaussian kernel on Day-of-Year and Age (years) to assign 
   continuous weights, prioritizing close calendar matches and recent years.
2. Removes the hard 3-week threshold, allowing gradual transitions between 
   relying on the latest observation versus long-term seasonal patterns.
3. Includes a robust fallback to the global mean of valid history if 
   kernel weights become negligible, preventing degenerate predictions.
"""

import json
import numpy as np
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
        
        # Ensure admissions are numeric, dropping any corrupted rows
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
        df = df.dropna(subset=["admissions"])

        # Load task configuration
        with task_path.open("r", encoding="utf-8") as f:
            task = json.load(f)

        target_date = pd.to_datetime(task["target_end_date"])

        # CONSTRAINT: Never use future observations.
        valid_mask = df["date"] <= target_date
        valid_hist = df[valid_mask].copy()

        if valid_hist.empty:
            prediction = 0.0
        else:
            target_doy = target_date.dayofyear
            
            # Compute Day-of-Year differences (absolute)
            doy_diff = (valid_hist["date"].dt.dayofyear - target_doy).abs()
            
            # Compute Age in years relative to target
            age_years = target_date.year - valid_hist["date"].dt.year
            
            # Kernel Parameters
            sigma_days = 5.0  # Controls seasonal bandwidth
            alpha_years = 0.5  # Controls recency decay
            
            # Calculate weights
            w_seasonal = np.exp(-(doy_diff / sigma_days) ** 2)
            w_recency = np.exp(-alpha_years * age_years)
            
            weights = w_seasonal * w_recency
            
            total_weight = weights.sum()
            
            if total_weight > 1e-9:
                prediction = float(np.dot(valid_hist["admissions"], weights) / total_weight)
            else:
                # Fallback to global mean if weights are negligible
                prediction = float(valid_hist["admissions"].mean())

    except Exception as e:
        print(f"Prediction failed: {e}")
        prediction = 0.0

    # Ensure output is a finite non-negative number
    prediction = max(0.0, float(np.clip(prediction, 0, np.finfo(float).max)))

    # Write result
    result = {"prediction": prediction}
    output_path.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```