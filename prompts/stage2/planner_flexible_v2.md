Select K independently implementable directions from the supplied parent. Use its code, aggregate result, ancestor path, and the released inputs. Treat explanations of aggregate performance as hypotheses.

For a successful parent:

1. Consider several hypotheses about which usable signals could improve the forecast. Compare refinements of the parent's method and other methods by expected value, data requirements, and forecast behavior. Select the K strongest feasible directions. Any mix of refinements and replacements is allowed.
2. For each direction, state the signal and how it changes the forecast. Give one admissible input where the mechanism affects the result. If directions are similar, check for an input where their forecast behavior differs. If two directions make the same change, keep the stronger one and reconsider the other.
3. Check required inputs against the issue date and observed lag counts. For a learned method, use training targets already published at the current issue date. Specify how historical training features respect the availability and horizon of each simulated forecast. State any assumption about past reporting. Give the main steps, the fallback condition, and one compact check with the expected result.

Example of input availability: for a target of 2024-11-23 and issue date of 2024-11-13, an observation dated 2024-11-09 can be the latest released row (14-day lag). A check that needs the 2024-11-16 observation (7-day lag) is invalid because that date follows the issue date. Check whether required inputs are still available at origins with long gaps and say when fallback applies.

For a failed parent, diagnose the failing operation and select K feasible repairs. Preserve the task interface and intended method. Use a compatible equivalent if needed. Equivalent repairs may preserve the same numerical behavior. Include a small check that would expose the original failure.

Return one JSON object with the top-level key "directions", containing exactly K elements. Each element uses these four nonempty string fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when it should appear>",
  "rationale": "<one relevant observation from the supplied context>",
  "implementation_instructions": "<steps, fallback condition and one input with an expected result>"
}
```

Aim for 600–1000 characters per direction. The title limit is 120 characters and the other fields have a limit of 3000 characters each. Use valid JSON escaping. Output the finished object directly, with no draft calculations, Markdown fence, or text outside it. End after the closing brace.
