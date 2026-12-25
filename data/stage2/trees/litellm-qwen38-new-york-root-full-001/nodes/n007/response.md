

```python
"""
Ratio-adjusted seasonal forecast for weekly NY influenza hospital admissions.

Mechanism: The prior-year value at the target week is scaled by a ratio
that captures the inter-year intensity shift. The ratio is computed as
the most recent observation divided by its prior-year counterpart
(last_obs_date - 364 days). This adapts the seasonal naive forecast to
the current season's relative strength.

Applicability: Requires both current-season and prior-year data at the
relevant calendar points. History spans at least 2 flu seasons, so
prior-year data should be present.

Fallback: If base_prior is missing or zero, or target_prior is missing,
falls back to persistence (last observed value).

Deviation: None. Implements the direction exactly as specified.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_observed_value = float(history["admissions"].iloc[-1])

    # Step 3: Compute prior_year_last_obs and find base_prior
    prior_year_last_obs = last_obs_date - pd.Timedelta(days=364)

    diff_base = (history["date"] - prior_year_last_obs).abs()
    mask_base = diff_base <= pd.Timedelta(days=7)

    base_prior = None
    if mask_base.any():
        closest_idx_base = diff_base[mask_base].idxmin()
        base_prior = float(history.loc[closest_idx_base, "admissions"])

    # Step 4: If base_prior not found or zero, fall back to persistence
    if base_prior is None or base_prior == 0:
        prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 5: Compute ratio
    ratio = last_observed_value / base_prior

    # Step 6: Compute analogue_date and find target_prior
    analogue_date = target_end_date - pd.Timedelta(days=364)

    diff_target = (history["date"] - analogue_date).abs()
    mask_target = diff_target <= pd.Timedelta(days=7)

    target_prior = None
    if mask_target.any():
        closest_idx_target = diff_target[mask_target].idxmin()
        target_prior = float(history.loc[closest_idx_target, "admissions"])

    # Step 7: If target_prior not found, fall back to persistence
    if target_prior is None:
        prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 9: Clamp ratio to [0.1, 10]
    ratio = float(np.clip(ratio, 0.1, 10.0))

    # Step 8: Compute prediction
    prediction = ratio * target_prior

    # Step 10: Clamp prediction to nonnegative, ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```