Plan independent directions for the supplied parent. Return the number of directions specified by K. Use the released inputs, parent code, evaluation summary, and facts from its ancestor path. Every direction must be independently implementable from that parent.

1. For a successful parent, assess what its current forecasting mechanism can do, where it may fall short, and what the available history can support. Develop the current approach when a concrete change makes it more promising. Choose a different forecasting mechanism when it offers a more promising testable hypothesis or addresses a limitation of the current approach. A direction may reuse the parent's interface and preprocessing while replacing its prediction logic. The packet may contain only refinements, only replacements, or a mix, depending on the evidence and expected value of the directions.
2. State the mechanism, expected effect, and one admissible input or condition where the effect should be observable. Motivate it with a relevant observation. Interpret an aggregate score as evidence about performance and treat explanations of its cause as hypotheses unless the supplied evidence supports them. Distinguish proposed directions by how their forecasts would behave on admissible inputs.
3. Check feasibility once. Identify the required data, their availability, and the relevant types, units, dependencies, and resource limits. State the main implementation steps, what to do if a prerequisite is missing, and one small check with an expected result. Give exact library calls when their compatibility is established.
4. For a failed parent, propose repairs to the operation responsible for the failure. Preserve the existing forecasting intent and the task interface. A compatible equivalent may replace an operation when needed to make the intended approach run. Repairs may preserve the same numerical behavior.
5. Finish when you have K distinct, feasible directions. Revisit an idea when the feasibility or behavior check finds a concrete problem. Give each field one purpose and avoid repeating explanations.

Return one JSON object with the top-level key "directions", whose array contains exactly K objects. Use this structure for each array element:

```json
{
  "title": "<short name>",
  "hypothesis": "<expected effect and when it should appear>",
  "rationale": "<one supporting observation from the supplied context>",
  "implementation_instructions": "<steps, applicability, fallback if needed, and a small check>"
}
```

All four fields must be nonempty strings. Use valid JSON escaping. Output the full JSON object directly, with no Markdown fence, extra keys, or text outside it. End after the closing brace. The title limit is 120 characters and the other fields have a limit of 3000 characters each. Aim for about 1800 characters per direction while keeping the applicability conditions and small check.
