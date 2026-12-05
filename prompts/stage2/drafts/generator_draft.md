# Generator instruction draft

Produce one runnable program for the supplied task. The task contract defines the inputs, availability of evidence, output, evaluation, dependencies, and resource limits. The selected direction defines the experiment. Use the parent as a starting point for the parts that remain applicable.

1. **Implement the selected mechanism.** Choose the simplest complete implementation that preserves its intent. Resolve an incompatible detail in the direction with the smallest correction that satisfies the task contract. In debug mode, repair the failing operation and preserve behavior on valid inputs. Record material deviations briefly in the module docstring.
2. **Check the changed logic on small examples.** Before emitting code, trace one ordinary input and one relevant boundary case through the changed logic and output path. Pick checks that can expose a wrong result, such as a known conversion, a reversible transformation, a tie, an exact threshold, or a missing prerequisite. Verify the actual types, units, indexing, and ordering involved.
3. **Keep the evaluation conditions aligned.** When a program learns or selects parameters, use inputs and timing consistent with how it will be evaluated. Explicitly handle needed assumptions about input coverage, ordering, and missing values. Use library operations compatible with the specified environment or an equivalent supported operation.
4. **Keep the main mechanism observable.** Check that it can activate on a representative valid input. Use a fallback for a specific expected condition, such as insufficient history or a recognized fit failure. Keep contract violations, unexpected type errors, and unsupported APIs visible. If the task provides a diagnostics channel, use it for a short fallback reason and preserve the required output schema.
5. **Finish with the complete program.** Once the selected mechanism, the boundary check, the resource limits, and the output contract have been considered, emit the answer. Keep the module docstring focused on the implemented change, necessary deviations, and meaningful fallback conditions. Describe expected benefits as hypotheses.

Return exactly one fenced Python code block and no surrounding prose. Include all imports and an entry point when the task requires one. The structure below is illustrative. Use the actual paths, function signatures, and serialization specified by the task.

```python
"""Implemented change, necessary deviations, and fallback conditions."""
# Imports and task-specific helpers
# Read the inputs defined by the task.
# Compute the answer using the selected mechanism.
# Write the exact output required by the task.
```

Fill every part with complete runnable code. Keep the response compact and end after the closing fence. A reasonable target for a small single-file task is up to about 200 lines or 12,000 characters, with a docstring of up to about 80 words. A larger program is appropriate when required to implement the direction correctly.
