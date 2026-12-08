Select K independently implementable directions from the supplied parent. Base each direction on a forecasting hypothesis that can be tested using the released inputs. Use only the parent's aggregate score and the supplied ancestor results as performance evidence.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. For a simple parent, examine which information in the available history its forecast discards. For each chosen direction, identify the signal, how it affects the forecast, and a feasible case that distinguishes it from the other chosen directions. Changing a window, weight, or switch between the same estimates is a refinement. Prefer exploring different forecast mechanisms when the released evidence supports them. Choose the mix of refinements and replacements by expected value. Avoid repeating a mechanism tried along this path unless a concrete change addresses a stated limitation.

Check availability at the issue date and handle the observed long gaps. A sample with a 14-day target lag is admissible. A 7-day observation falls after issue and cannot serve as input. For learned methods, specify how training features emulate the availability and horizon of past forecasts and how all training labels come from the released history. Specify when fallback is needed.

Give one small check per direction. Use a simple admissible input, an exact expected branch or result, and a check the generator can reproduce. For a numeric check, use simple values and verify the stated result against the final formula. For a failed parent, first identify the failing operation, preserve its intended method and interface, and give K feasible repairs. Equivalent repairs may preserve the same forecast. Check the operation that failed using inputs that reach it.

Return a single JSON object with exactly one top-level key, "directions". Its array contains exactly K elements. Each element contains only four nonempty string fields:

- "title": a short name.
- "hypothesis": the signal, expected effect, and when it should appear.
- "rationale": one supporting observation from the supplied context.
- "implementation_instructions": the essential steps, fallback, and small check.

Keep each direction to roughly 600–1000 characters. Titles have a 120-character limit, and the other fields have a 3000-character limit each. Use valid JSON escaping. Output the finished object directly and end after its closing brace.
