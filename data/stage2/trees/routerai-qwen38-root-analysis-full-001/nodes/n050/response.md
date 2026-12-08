```python
#!/usr/bin/env python3
"""
Additive seasonal-bridge for short-lag influenza forecasting.

Mechanism:
- Short-lag regime (target_lag_days <= 14):
  Find A = admissions at nearest row to (target_end_date - 364d) within 7d tolerance.
  Find B = admissions at nearest row to (last_observed_date - 364d) within 7d tolerance.
  If both A and B exist:
    - If base (last obs) > 1000: prediction = base + (A - B)  [additive form]
    - Else: prediction = base * clip(A/B, 0.5, 2.0)  [multiplicative form]
  If only A exists: prediction = A if A > 0 else base.
  If neither exists: prediction = base.
  Clip to [0, inf].
- Long-lag regime (target_lag_days > 14): Seasonal-ratio adjusted annual analogue
  using median of last 4 observations' YoY ratios, clipped to [0.5, 2.0].
- Fewer than 55 rows in long-lag: median of all observations.
- Zero rows: 0.0. One row: that value.

Deviation from parent: The short-lag branch uses an additive form (base + (A-B))
when the base level is high (>1000), because the absolute week-over-week change
is more stable than the ratio during peak flu season. The multiplicative form is
retained for lower base levels where proportional scaling is more appropriate.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: additive seasonal-bridge
            base = float(df["admissions"].iloc[-1])

            # Find A: nearest row to target_end_date - 364 days (within 7 days)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs_a = (df["date"] - target_analogue_date).abs()
            a_idx = date_diffs_a.idxmin()
            a_diff_days = int(date_diffs_a.min().days)

            # Find B: nearest row to last_observed_date - 364 days (within 7 days)
            last_analogue_date = last_observed_date - pd.Timedelta(days=364)
            date_diffs_b = (df["date"] - last_analogue_date).abs()
            b_idx = date_diffs_b.idxmin()
            b_diff_days = int(date_diffs_b.min().days)

            A = float(df.loc[a_idx, "admissions"]) if a_diff_days <= 7 else None
            B = float(df.loc[b_idx, "admissions"]) if b_diff_days <= 7 else None

            if A is not None and B is not None:
                if base > 1000:
                    # Additive form: absolute delta is more stable at high levels
                    prediction = base + (A - B)
                else:
                    # Multiplicative form for lower base levels
                    if B > 0:
                        r = A / B
                        r = float(np.clip(r, 0.5, 2.0))
                        prediction = base * r
                    else:
                        prediction = A if A > 0 else base
            elif A is not None:
                prediction = A if A > 0 else base
            else:
                prediction = base
        else:
            # Long-lag: seasonal-ratio adjusted annual analogue (unchanged from parent)
            if n_rows >= 55:
                # Step 1: Find target's annual analogue
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A = float(df.loc[target_analogue_idx, "admissions"])

                # Step 2: For last 4 observations, find their annual analogues
                last_4 = df.iloc[-4:]
                ratios = []
                for _, row in last_4.iterrows():
                    obs_date = row["date"]
                    obs_value = float(row["admissions"])
                    analogue_date = obs_date - pd.Timedelta(days=364)
                    date_diffs = (df["date"] - analogue_date).abs()
                    analogue_idx = date_diffs.idxmin()
                    analogue_value = float(df.loc[analogue_idx, "admissions"])
                    if analogue_value > 0:
                        ratios.append(obs_value / analogue_value)

                # Step 3 & 4: Compute median ratio and decide
                if len(ratios) >= 2:
                    R = float(np.median(ratios))
                    if 0.5 <= R <= 2.0:
                        prediction = A * R
                    else:
                        prediction = A
                else:
                    prediction = A
            else:
                prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```