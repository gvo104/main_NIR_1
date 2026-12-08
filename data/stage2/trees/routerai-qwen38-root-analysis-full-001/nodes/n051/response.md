```python
#!/usr/bin/env python3
"""
Phase-aware ratio clip for long-lag influenza forecasting.

Mechanism:
- Short-lag regime (target_lag_days <= 14):
  Seasonal-bridge ratio (unchanged from parent). Find A (nearest to target_end_date - 364d)
  and B (nearest to last_observed_date - 364d), each within 7 days tolerance.
  If both exist and B > 0, prediction = base * clip(A/B, 0.5, 2.0).
  Fallbacks: if only A exists use A; if neither exists use base.
- Long-lag regime (target_lag_days > 14):
  If n_rows >= 55:
    1. Find A = admissions at nearest row to (target_end_date - 364d).
    2. Compute YoY ratios for last 4 observations (obs / nearest 364d analogue, where analogue > 0).
    3. If len(ratios) >= 2:
       - Phase mismatch check: if last_obs_value < 0.5 * A, use tight clip [0.8, 1.3];
         otherwise use standard clip [0.5, 2.0].
       - prediction = A * clip(median(ratios), clip_low, clip_high)
    4. If len(ratios) < 2: prediction = A
  If n_rows < 55: prediction = median of all admissions.
- Fallbacks: n_rows=0 → 0.0; n_rows=1 → that value.

Deviation from parent: The long-lag branch now always applies a clip to the median YoY ratio
rather than falling back to A when R is outside [0.5, 2.0]. The clip range is adaptive:
tight [0.8, 1.3] when there is a phase mismatch (last_obs < 0.5*A), standard [0.5, 2.0] otherwise.
This provides a more nuanced scaling that accounts for seasonal phase differences between the
current observation period and the target period.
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
            # Short-lag: seasonal-bridge ratio (unchanged from parent)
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
            # Long-lag: phase-aware ratio clip
            if n_rows >= 55:
                # Step 1: Find target's annual analogue A
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A = float(df.loc[target_analogue_idx, "admissions"])

                # Step 2: Compute YoY ratios for last 4 observations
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

                # Step 3: Determine clip range based on phase mismatch
                last_obs_value = float(df["admissions"].iloc[-1])
                if last_obs_value < 0.5 * A:
                    clip_low, clip_high = 0.8, 1.3
                else:
                    clip_low, clip_high = 0.5, 2.0

                # Step 4: Apply prediction
                if len(ratios) >= 2:
                    R = float(np.median(ratios))
                    R_clipped = float(np.clip(R, clip_low, clip_high))
                    prediction = A * R_clipped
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