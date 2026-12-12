"""
Weekly CA influenza hospital admissions forecasting with seasonal-ratio short-lag nowcast.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Compute target_prior = target_end_date - 364 days.
  * Find anchor value: exact history date match for target_prior; else linear
    interpolation between nearest before/after within 42 days; else nearest overall;
    else last_value.
  * For the last min(4, n) rows, compute ref = row_date - 364 days. Find a history
    date within 7 days of ref. If matched prior value > 0, add row_value/prior_value
    to the ratio list.
  * If any ratios exist: ratio = median(ratios) clamped to [0.5, 2.0]; else ratio = 1.
  * seasonal = anchor * ratio
  * prediction = 0.5 * last_value + 0.5 * seasonal
- If lag_days > 28 (long lag):
  * Retain parent's median point-wise seasonal ratio scaling approach with baseline
    detection, contiguous season blocks, and point-wise ratio matching.

Applicability: The short-lag branch exploits the fact that when the last observation
is within 4 weeks of the target, the prior-year value at the target calendar position
scaled by recent seasonal ratios provides a strong seasonal signal. Blending 50/50
with the last observed value adds robustness against ratio noise from a small number
of matched pairs.

Deviation: The "within 7 days" matching uses absolute calendar distance between the
reference date (row_date - 364) and any history date. Since 364 days = 52 weeks
preserves Saturday alignment, this is the natural interpretation.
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short lag: seasonal-ratio nowcast
            target_prior = target_end_date - pd.Timedelta(days=364)

            # Step 1: Find anchor value at target_prior
            mask_exact = df["date"] == target_prior
            if mask_exact.any():
                anchor = float(df.loc[mask_exact, "admissions"].iloc[0])
            else:
                # Find nearest before and after
                before_mask = df["date"] < target_prior
                after_mask = df["date"] > target_prior

                if before_mask.any():
                    nearest_before_idx = df.index[before_mask][-1]
                    nearest_before_date = df["date"].iloc[nearest_before_idx]
                    nearest_before_val = float(
                        df["admissions"].iloc[nearest_before_idx]
                    )
                else:
                    nearest_before_idx = None
                    nearest_before_date = None
                    nearest_before_val = None

                if after_mask.any():
                    nearest_after_idx = df.index[after_mask][0]
                    nearest_after_date = df["date"].iloc[nearest_after_idx]
                    nearest_after_val = float(df["admissions"].iloc[nearest_after_idx])
                else:
                    nearest_after_idx = None
                    nearest_after_date = None
                    nearest_after_val = None

                before_within = (
                    nearest_before_date is not None
                    and (target_prior - nearest_before_date).days <= 42
                )
                after_within = (
                    nearest_after_date is not None
                    and (nearest_after_date - target_prior).days <= 42
                )

                if before_within and after_within:
                    d1 = (target_prior - nearest_before_date).days
                    d2 = (nearest_after_date - target_prior).days
                    total = d1 + d2
                    anchor = (
                        nearest_before_val
                        + (nearest_after_val - nearest_before_val) * d1 / total
                    )
                elif before_within:
                    anchor = nearest_before_val
                elif after_within:
                    anchor = nearest_after_val
                else:
                    # Nearest overall
                    date_diffs = (df["date"] - target_prior).abs()
                    min_idx = date_diffs.idxmin()
                    anchor = float(df["admissions"].iloc[min_idx])

            # Step 2: Compute ratios from last min(4, n) rows
            recent_count = min(4, n)
            recent = df.iloc[-recent_count:]

            ratios = []
            for i in range(len(recent)):
                row_date = recent["date"].iloc[i]
                row_value = float(recent["admissions"].iloc[i])
                ref_date = row_date - pd.Timedelta(days=364)

                # Find history date within 7 days of ref_date
                date_diffs = (df["date"] - ref_date).abs()
                min_diff = date_diffs.min()
                if min_diff <= pd.Timedelta(days=7):
                    min_idx = date_diffs.idxmin()
                    prior_val = float(df["admissions"].iloc[min_idx])
                    if prior_val > 0:
                        ratios.append(row_value / prior_val)

            # Step 3: Compute ratio
            if len(ratios) > 0:
                ratio = float(np.median(ratios))
                ratio = max(0.5, min(2.0, ratio))
            else:
                ratio = 1.0

            # Step 4: Compute prediction
            seasonal = anchor * ratio
            prediction = 0.5 * last_value + 0.5 * seasonal

        else:
            # Long lag: parent's median point-wise seasonal ratio scaling
            values = df["admissions"].values.astype(float)
            dates = df["date"].values

            # Determine baseline
            if n < 20:
                baseline = 50.0
            else:
                baseline = float(np.percentile(values, 10))

            # Step 1: Find current season (contiguous block from end where values > baseline)
            current_start = n - 1
            while current_start > 0 and values[current_start] > baseline:
                current_start -= 1
            if current_start == 0 and values[0] > baseline:
                current_block_start = 0
            else:
                current_block_start = current_start + 1

            current_dates = dates[current_block_start:]
            current_values = values[current_block_start:]

            # Step 2: Find prior season
            prior_dates = None
            prior_values = None
            i = current_block_start - 1

            while i >= 0:
                if values[i] <= baseline:
                    i -= 1
                else:
                    prior_end = i
                    prior_start = i
                    while prior_start > 0 and values[prior_start] > baseline:
                        prior_start -= 1
                    prior_dates = dates[prior_start : prior_end + 1]
                    prior_values = values[prior_start : prior_end + 1]
                    break

            # Step 3: Compute point-wise ratios at matching calendar positions
            ratios_long = []
            if prior_dates is not None and len(prior_dates) > 0:
                prior_ts = pd.DatetimeIndex(prior_dates)
                for idx in range(len(current_dates)):
                    curr_date = pd.Timestamp(current_dates[idx])
                    curr_val = current_values[idx]
                    target_prior_date = curr_date - pd.Timedelta(days=364)
                    diffs = np.abs((prior_ts - target_prior_date).days)
                    min_diff_idx = int(np.argmin(diffs))
                    min_diff = int(diffs[min_diff_idx])
                    if min_diff <= 7:
                        prior_val = prior_values[min_diff_idx]
                        if prior_val > 0:
                            ratios_long.append(curr_val / prior_val)

            # Step 4: Compute median ratio
            median_ratio = None
            if len(ratios_long) >= 3:
                median_ratio = float(np.median(ratios_long))
                median_ratio = max(0.3, min(3.0, median_ratio))

            # Step 5: Find prior-year target-week value
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            prior_year_value = None
            if min_diff <= pd.Timedelta(days=7):
                prior_year_value = float(df["admissions"].iloc[min_diff_pos])

            # Step 6: Compute prediction with fallbacks
            if prior_year_value is not None and median_ratio is not None:
                prediction = prior_year_value * median_ratio
            elif prior_year_value is not None:
                prediction = prior_year_value
            elif median_ratio is not None and len(current_values) > 0:
                prediction = float(np.median(current_values)) * median_ratio
            else:
                prediction = float(np.median(values))

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Clip to [0, 10000]
    prediction = max(0.0, min(10000.0, prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
