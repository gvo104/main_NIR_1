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

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "For h<=4 short-lag origins, equal-weight OLS on up to 6 YoY ratios can overfit noisy early-ratio points; recency-weighted WLS with slope shrinkage and a blend to the most recent 3-ratio mean should reduce variance while preserving upward-ratio momentum, lowering MAE when the last observation is within 4 weeks of target.", "implementation_instructions": "Read task/history and sort by date. Let target=target_end_date, L=last date, h=(target-L).days/7. Define nearest(df,date,window,cutoff=None): rows <=cutoff if cutoff else all, within window, return value closest to date else None. S_target=nearest(target-364,14) then 28. If S_target is None or <=0: use mean of rows in target.month-1,target.month,target.month+1 modulo 12; if none, overall mean; if none 0. If h<=4: from up to 10 most recent rows, for obs_date use ref=nearest(obs_date-364,14,cutoff=obs_date); if ref is not None and ref>0, ratio=obs/ref, t=(target-obs_date).days/7, w=exp(-t/4)*ref/(ref+500). If at least 3 pairs: WLS ratio=a+b*t with weights w; if weighted t variance near zero set b=0; b_shrunk=b*min(1,(sum(w)/max(w))/5); rbar=sum(w*ratio)/sum(w); tbar=sum(w*t)/sum(w); ratio_trend=rbar-b_shrunk*tbar; static=weighted mean of last 3 valid ratios; ratio=0.7*ratio_trend+0.3*static; clip ratio [0.3,3]; pred=S_target*ratio. If 1-2 pairs: pred=S_target*clip(latest ratio,0.3,3). If 0 pairs: pred=S_target. If h>4: pred=S_target. If final nonfinite or <0 set 0 and write JSON.", "rationale": "Parent MAE 4328 beat n016 6759 by extrapolating ratio trend, but its 6 ratios are equal-weighted; short_lag recent rows 2024-10-12 to 2024-11-09 show a steep recent rise, so newer ratios should dominate.", "title": "Weighted recency YoY ratio-trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "h=(2024-11-23-2024-11-09)/7=2, S_target=4387 from 2023-11-25, and because the final ratio is clipped to [0.3,3], output is in [1316.1,13161.0]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4328.769375783764. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
YoY ratio trend extrapolation for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference S_target for the target week (target_end_date - 364 days).
- For short-lag origins (h <= 4 weeks): computes the year-over-year ratio for each of
  the last min(6, len(df)) observations. Each ratio is paired with its temporal distance
  from the target (weeks_before_target). A linear trend is fitted via OLS (numpy polyfit)
  to these (t, ratio) pairs and projected to t=0 (the target date). This captures the
  momentum of the YoY ratio during the autumn rise phase, where the ratio itself is
  trending upward as the current season accelerates relative to last year.
- For long-lag origins (h > 4 weeks): falls back to pure seasonal naive (S_target).

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and at least 3 observations have valid 52-week-prior references in the history.
- During the rise phase (Oct-Nov), the linear trend extrapolation should outperform
  a static ratio by capturing the acceleration.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in the same month ± 1 month.
3. If that subset is empty, use overall mean of all observations.
4. If fewer than 3 valid (t, ratio) pairs, use the single most recent ratio (clipped).
5. If 0 ratios available, fall back to pure S_target.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]

        h = (target_end_date - last_obs_date).days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: compute YoY ratios for last min(6, len(df)) observations
                n_obs = min(6, len(df))
                pairs = []  # list of (t, ratio) where t = weeks before target

                for i in range(1, n_obs + 1):
                    obs_date = df["date"].iloc[-i]
                    obs_value = float(df["admissions"].iloc[-i])

                    # 52-week-prior reference date
                    ref_date = obs_date - pd.Timedelta(days=364)
                    ref_value = find_nearest_value(df, ref_date, window_days=14)

                    if ref_value is not None and ref_value > 0:
                        ratio = obs_value / ref_value
                        t = (target_end_date - obs_date).days / 7.0
                        pairs.append((t, ratio))

                if len(pairs) >= 3:
                    # Fit OLS linear regression: ratio = a + b*t
                    t_arr = np.array([p[0] for p in pairs], dtype=np.float64)
                    r_arr = np.array([p[1] for p in pairs], dtype=np.float64)
                    # polyfit degree 1 returns [slope, intercept]
                    coeffs = np.polyfit(t_arr, r_arr, 1)
                    b, a = coeffs
                    # Project to t=0 (the target date)
                    ratio_target = a + b * 0.0
                    ratio_target = float(np.clip(ratio_target, 0.3, 3.0))
                    prediction = S_target * ratio_target
                elif len(pairs) >= 1:
                    # Fewer than 3 pairs: fall back to single most recent ratio
                    # pairs[0] corresponds to i=1, which is the most recent observation
                    ratio_target = float(np.clip(pairs[0][1], 0.3, 3.0))
                    prediction = S_target * ratio_target
                else:
                    # 0 ratios: fall back to pure S_target
                    prediction = S_target
            else:
                # Long-lag: pure seasonal naive
                prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,
                target_month,
                (target_month % 12) + 1,
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
