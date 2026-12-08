{
  "directions": [
    {
      "title": "Weighted recency YoY ratio-trend",
      "hypothesis": "For h<=4 short-lag origins, equal-weight OLS on up to 6 YoY ratios can overfit noisy early-ratio points; recency-weighted WLS with slope shrinkage and a blend to the most recent 3-ratio mean should reduce variance while preserving upward-ratio momentum, lowering MAE when the last observation is within 4 weeks of target.",
      "rationale": "Parent MAE 4328 beat n016 6759 by extrapolating ratio trend, but its 6 ratios are equal-weighted; short_lag recent rows 2024-10-12 to 2024-11-09 show a steep recent rise, so newer ratios should dominate.",
      "implementation_instructions": "Read task/history and sort by date. Let target=target_end_date, L=last date, h=(target-L).days/7. Define nearest(df,date,window,cutoff=None): rows <=cutoff if cutoff else all, within window, return value closest to date else None. S_target=nearest(target-364,14) then 28. If S_target is None or <=0: use mean of rows in target.month-1,target.month,target.month+1 modulo 12; if none, overall mean; if none 0. If h<=4: from up to 10 most recent rows, for obs_date use ref=nearest(obs_date-364,14,cutoff=obs_date); if ref is not None and ref>0, ratio=obs/ref, t=(target-obs_date).days/7, w=exp(-t/4)*ref/(ref+500). If at least 3 pairs: WLS ratio=a+b*t with weights w; if weighted t variance near zero set b=0; b_shrunk=b*min(1,(sum(w)/max(w))/5); rbar=sum(w*ratio)/sum(w); tbar=sum(w*t)/sum(w); ratio_trend=rbar-b_shrunk*tbar; static=weighted mean of last 3 valid ratios; ratio=0.7*ratio_trend+0.3*static; clip ratio [0.3,3]; pred=S_target*ratio. If 1-2 pairs: pred=S_target*clip(latest ratio,0.3,3). If 0 pairs: pred=S_target. If h>4: pred=S_target. If final nonfinite or <0 set 0 and write JSON.",
      "check": {
        "case_id": "short_lag",
        "observation_dates": [
          "2024-11-09",
          "2023-11-11",
          "2023-11-25"
        ],
        "expected": "h=(2024-11-23-2024-11-09)/7=2, S_target=4387 from 2023-11-25, and because the final ratio is clipped to [0.3,3], output is in [1316.1,13161.0]."
      }
    },
    {
      "title": "Horizon-matched LightGBM long-lag blend",
      "hypothesis": "For h>4 long-lag origins, pure seasonal naive discards the latest absolute level, YoY ratios, and calendar effects; a horizon-matched regularized LightGBM model trained on historical targets with the same lag_days can provide a small adjustment that reduces bias when current-season signals persist, while 80% seasonal naive controls variance.",
      "rationale": "The validation set has 7 long-lag origins (161-203 days) where parent uses only S_target; long_lag supplies 2024-04-27=2337, 2023-04-29=909, and 2023-11-18=3422, so a horizon-matched model can use current level and YoY contrast.",
      "implementation_instructions": "Read task/history and sort. target=target_end_date; L=last date; lag_days=(target-L).days; h=lag_days/7. Define nearest(df,date,window,cutoff=None) as rows <=cutoff within window. S_target=nearest(target-364,14) then 28. Define features(Ld,Td,cutoff): use rows <=cutoff; y1=nearest(Ld,7,cutoff) or 0; y2=nearest(Ld-7,7,cutoff) or 0; y3=nearest(Ld-14,7,cutoff) or 0; r1=nearest(Ld-364,14,cutoff) or 0; ratio1=y1/r1 if r1>0 else 0; r3=nearest(Ld-378,14,cutoff) or 0; ratio3=y3/r3 if r3>0 else 0; S=nearest(Td-364,14,cutoff) then 28, 0 if missing; h_weeks=(Td-Ld).days/7; month=Td.month; week=Td.isocalendar().week; return [y1,y2,y3,ratio1,ratio3,S,h_weeks,month,week]. Build X,y: for each Td in df.date with Td<=L: Lc=Td-Timedelta(days=lag_days); Ld=latest df.date <=Lc; skip if Ld is None, Ld>=Td, or Lc-Ld>7 days; Sd=nearest(Td-364,14,cutoff=Ld) then 28; skip if Sd is None or <=0; append features(Ld,Td,Ld) and y=admissions at Td. If h>4 and len(X)>=10: fit LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=2, num_leaves=4, min_child_samples=10, subsample=0.9, colsample_bytree=0.9, random_state=0, n_jobs=1, verbose=-1); model_pred=predict(features(L,target,L))[0]; if not finite set 0; clip model_pred [0,10000]; if S_target>0 pred=0.8*S_target+0.2*model_pred else pred=model_pred. Else if S_target>0 and h<=4: use parent short-lag YoY ratio trend (up to 6 ratios, OLS vs weeks before target, clip [0.3,3], latest ratio if <3, else S_target); elif S_target>0 pred=S_target; else same-month mean then overall mean. If final nonfinite or <0 set 0; write JSON.",
      "check": {
        "case_id": "long_lag",
        "observation_dates": [
          "2024-04-27",
          "2023-11-18",
          "2023-04-29"
        ],
        "expected": "lag_days=203 so h>4; S_target=3422 from 2023-11-18; 83 weekly rows ending 2024-04-27 satisfy min_rows=10, so the long-lag branch is taken and, with any model clipped to [0,10000] or fallback S_target, output is in [2737.6,4737.6]."
      }
    }
  ]
}