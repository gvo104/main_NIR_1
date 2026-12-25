

```python
"""
Multi-year seasonal average for long-lag forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days
    (short-lag branch):
      a. If at least 2 observations exist:
         prediction = last_val + 0.5 * (last_val - prev_val)
      b. If only 1 observation exists:
         prediction = last_val (persistence fallback).
  - If the gap > 28 days (long-lag branch):
      a. For each offset in [364, 728, 1092]:
         - anchor = target_end_date - offset days
         - Find 3 observations closest to anchor-7, anchor, anchor+7
         - If all 3 closest observations are within 21 days of their target dates:
           year_mean = mean of their values; append to list.
      b. If list is non-empty: prediction = mean(list).
      c. Fallback: if list is empty, prediction = last_val.
  - Clamp to max(0, prediction).

Deviation from direction: The direction says "If all 3 found" without specifying
a distance threshold. A 21-day (3-week) maximum distance is used to determine
whether an observation is "found" for a given target date. This prevents anchors
whose target dates fall outside the available history from contributing spurious
values (e.g., the 3-year anchor when history is only ~1.6 years long).

Control check (sample n057):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 > 28
  - Offset 364: anchor = 2023-11-18, targets = [2023-11-11, 2023-11-18, 2023-11-25]
    All within history range (2022-10-01 to 2024-04-27), all found → year_mean_1
  - Offset 728: anchor = 2022-11-18, targets = [2022-11-11, 2022-11-18, 2022-11-25]
    All within history range, all found → year_mean_2
  - Offset 1092: anchor = 2021-11-18, targets = [2021-11-11, 2021-11-18, 2021-11-25]
    History starts 2022-10-01, closest obs is ~324 days away > 21 → NOT found
  - prediction = mean(year_mean_1, year_mean_2)
"""

import json
import os
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: damped trend
        if len(df) >= 2:
            prev_val = float(df["admissions"].iloc[-2])
            prediction = last_val + 0.5 * (last_val - prev_val)
        else:
            prediction = last_val
    else:
        # Long-lag branch: multi-year seasonal 3-week window average
        offsets = [364, 728, 1092]
        max_distance_days = 21  # 3-week threshold for "found"

        year_means = []
        for offset in offsets:
            anchor = target_end_date - pd.Timedelta(days=offset)
            target_dates = [
                anchor - pd.Timedelta(days=7),
                anchor,
                anchor + pd.Timedelta(days=7),
            ]

            values = []
            all_found = True
            for td in target_dates:
                diffs = (df["date"] - td).abs()
                idx = diffs.idxmin()
                min_diff = diffs.loc[idx]
                if min_diff <= pd.Timedelta(days=max_distance_days):
                    values.append(float(df["admissions"].iloc[idx]))
                else:
                    all_found = False
                    break

            if all_found and len(values) == 3:
                year_means.append(sum(values) / len(values))

        if year_means:
            prediction = sum(year_means) / len(year_means)
        else:
            prediction = last_val

    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```