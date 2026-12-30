

```python
#!/usr/bin/env python3
"""
Long-lag current-season scaled prior-year anchor.

Mechanism:
- Parse history.csv robustly with pd.to_numeric(errors='coerce'), parse dates,
  drop nonfinite, clip negative to 0, sort.
- If empty, prediction=0.
- If target_end_date <= last_date, prediction=last_value.
- Else compute lag_days = (target_end_date - last_date).days.
- If lag <= 28 (short-lag):
  - A_t = nearest to (target_end_date - 364d) within 7d
  - A_l = nearest to (last_date - 364d) within 7d
  - If A_t>0 and A_l>0: ratio=clamp(last_value/A_l, 0.5, 2.0), pred=A_t*(1+0.5*(ratio-1))
  - Else: pred=A_t if A_t>0 else last_value
- If lag > 28 (long-lag):
  - A_t = nearest to (target_end_date - 364d) within 7d, else nearest to (target_end_date - 365d) within 28d
  - A_l = nearest to (last_date - 364d) within 7d
  - If A_t>0 and A_l>0: ratio=clamp(last_value/A_l, 0.5, 2.0), pred=A_t*(1+0.5*(ratio-1))
  - If A_l<=0 or missing but A_t>0: pred=A_t
  - If A_t missing/zero: pred=last_value
- Clip to 0, ensure finite, write JSON.

Applicability: For long-lag origins (161-203 days), the latest spring observation carries
current-season intensity information that a prior-year-only anchor discards. The damped
scaling makes the long-lag forecast depend on the current season's relative intensity.

Deviation from parent: The parent's long-lag branch used the prior-year target value directly
without any current-season adjustment. This implementation adds a damped current-season
scaling factor (last_value / A_l) to the prior-year target, making the forecast responsive
to the current season's intensity relative to the prior year.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value at the history date closest to target_date,
    accepting only dates within max_days. Returns None if no suitable date found."""
    if df.empty:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        val = df["admissions"].iloc[closest_idx]
        if pd.notna(val) and math.isfinite(val) and val >= 0:
            return float(val)
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Robust parsing
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Drop rows with NaT dates or non-finite admissions
        df = df.dropna(subset=["date", "admissions"])

        # Clip negative values to 0
        df["admissions"] = df["admissions"].clip(lower=0)

        # Sort by date
        df = df.sort_values("date").reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1].to_pydatetime()
            last_value = float(df["admissions"].iloc[-1])

            # If target_end_date is not after last_date, just use last_value
            if target_end_date <= last_date:
                prediction = last_value
            else:
                lag_days = (target_end_date - last_date).days

                if lag_days <= 28:
                    # Short-lag regime
                    target_prior = target_end_date - timedelta(days=364)
                    last_prior = last_date - timedelta(days=364)

                    A_t = find_nearest_value(df, target_prior, max_days=7)
                    A_l = find_nearest_value(df, last_prior, max_days=7)

                    if A_t is not None and A_t > 0:
                        if A_l is not None and A_l > 0:
                            ratio = last_value / A_l
                            ratio = max(0.5, min(2.0, ratio))
                            prediction = A_t * (1.0 + 0.5 * (ratio - 1.0))
                        else:
                            prediction = A_t
                    else:
                        prediction = last_value
                else:
                    # Long-lag regime: current-season scaled prior-year anchor
                    target_prior_364 = target_end_date - timedelta(days=364)
                    target_prior_365 = target_end_date - timedelta(days=365)
                    last_prior = last_date - timedelta(days=364)

                    A_t = find_nearest_value(df, target_prior_364, max_days=7)
                    if A_t is None or A_t <= 0:
                        A_t = find_nearest_value(df, target_prior_365, max_days=28)

                    A_l = find_nearest_value(df, last_prior, max_days=7)

                    if A_t is not None and A_t > 0:
                        if A_l is not None and A_l > 0:
                            ratio = last_value / A_l
                            ratio = max(0.5, min(2.0, ratio))
                            prediction = A_t * (1.0 + 0.5 * (ratio - 1.0))
                        else:
                            prediction = A_t
                    else:
                        prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```