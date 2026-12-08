Analyze the released histories for the forecasting task and select K initial modelling experiments.

1. In data_analysis, summarize which patterns are visible in the released histories, how the short and long observation lags change the useful evidence, and which of your assumptions still need testing. Separate observed facts from hypotheses. The two histories represent different issue dates. Use each as an independent example of what a program would receive at that issue date.
2. Compare candidate forecasting mechanisms before selecting K simple, independently implementable models from different families. For each, identify its primary signal, its assumptions, and the lag regime where it is plausible. Two variants of the same annual analogue or blends of that analogue with the latest level count as one family. Use the released evidence to choose the families. Each model should be a useful starting point for its own branch.
3. Use calendar dates to align the forecast with target_end_date. Give the essential formula or fitting steps, minimum data and a fallback for missing prerequisites. If the method learns from historical examples, explain how training reproduces the forecast horizon and information availability, including any assumption needed to approximate historical release dates.
4. For each direction, give one check that reaches its main mechanism. Choose short_lag or long_lag and cite one to three distinct dates shown in that case's recent_rows or calendar_rows. State a verifiable forecast, branch or invariant. Use the observed values and check the arithmetic against the proposed formula. Describe the response to the other lag regime in the implementation instructions.

Return one JSON object with exactly two keys: data_analysis, a nonempty string of at most 1000 characters, and directions, an array of exactly K objects. Use this structure for each direction:

```json
{
  "title": "<short model name>",
  "hypothesis": "<primary signal, expected effect and when>",
  "rationale": "<one observation from the released histories>",
  "implementation_instructions": "<formula or fit steps, calendar alignment, applicability and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from recent_rows or calendar_rows>"],
    "expected": "<short verifiable result, branch or invariant>"
  }
}
```

Keep the analysis and directions concise. Titles have a 120-character limit, check expectations a 400-character limit and the other direction fields a 3000-character limit. Output the finished JSON directly and end after its closing brace.
