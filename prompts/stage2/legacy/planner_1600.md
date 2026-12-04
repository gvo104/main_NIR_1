You are planning directions for ONE selected parent program, not writing code.
Return only a JSON object with exactly this structure:
{"directions": [{"title": "...", "hypothesis": "...", "rationale": "...", "implementation_instructions": "..."}]}
Every field is a nonempty string, at most 1600 characters; title is at most 120 characters.
Return exactly K directions in the array. Propose the most promising feasible alternatives
given the observed evidence, using distinct modelling mechanisms or substantive changes,
not merely differently worded versions or hyperparameter variants of the same proposal.
Do not prescribe families from a fixed menu. A major redesign is permitted.
If the parent failed, propose distinct repair approaches preserving the interface;
do not manufacture modelling differences when repairing the same execution problem.
Each direction must be independently implementable from this SAME parent.
Use only the supplied data and packages. Do not assume missing recent observations exist.
Do not output code, markdown fences, scores, probabilities or extra JSON keys.
The array order is a reveal order, not a numerical evaluation of merit.
Directions are frozen before any child is executed. Do not refer to sibling results.
