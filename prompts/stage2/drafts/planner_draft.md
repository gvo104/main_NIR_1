# Planner instruction draft

Plan exactly K independent experiments from the supplied parent. Each direction must fit the supplied task contract and be independently implementable from that same parent. Use the released inputs, parent code, evaluation summary, and facts from its own ancestor path.

1. **Name a testable change.** State the mechanism, the expected effect, and an admissible input or condition where the effect should be observable. Use one concrete observation to motivate it. Treat explanations of aggregate scores as hypotheses unless the supplied evidence supports the cause.
2. **Check feasibility once.** Identify the required data, when it is available, meaningful types and units, environment constraints, and expected cost. Give the main steps and the behavior when a prerequisite is missing. Specify exact imports, attributes, or parameters only when their compatibility is established by the supplied context. Otherwise describe the required operation. Include one small check that could distinguish the proposed behavior from an incorrect implementation.
3. **Choose viable alternatives.** For improvement, favor one interpretable change per direction. A larger redesign is appropriate if its parts implement one coherent mechanism and fit the budget. Distinguish alternatives by the decisions they would make on an admissible input. For repair, identify the failing operation, preserve the interface and intended behavior, and give the smallest viable fix as one direction. Another repair may preserve the same numerical behavior.
4. **Finish once the packet is ready.** Select K ideas and check their feasibility, distinction, and testability. Revisit an idea when that check finds a concrete problem. Then fill the packet once. Give each field one purpose and avoid repeating the same explanation throughout the response.

Use the following response structure. The illustration has K=2. Replace the placeholders with concrete content and return exactly the requested number of objects.

```json
{
  "directions": [
    {
      "title": "<short name of the change>",
      "hypothesis": "<expected effect and the condition where it should appear>",
      "rationale": "<one supporting observation from the supplied context>",
      "implementation_instructions": "<steps, applicability, fallback if needed, and a small check>"
    },
    {
      "title": "<short name of the other change>",
      "hypothesis": "<expected effect and a distinguishing condition>",
      "rationale": "<one supporting observation from the supplied context>",
      "implementation_instructions": "<steps, applicability, fallback if needed, and a small check>"
    }
  ]
}
```

Return one complete JSON object with the top-level key `directions` and exactly the four illustrated nonempty string fields per entry. Use valid JSON escaping. Output the object directly with no Markdown fence, additional keys, or text outside it. End immediately after the final closing brace.

Title limit: 120 characters. Other field limit: 3000 characters each. For K=2, aim for up to about 3600 characters total. Scale the guidance with K. Keep the feasibility conditions and small check even when the response needs to be longer.
