Produce one runnable program for the supplied task. The task contract defines the inputs, availability of evidence, output, evaluation, dependencies, and resource limits. The selected direction defines the experiment. Use the parent as a starting point for the parts that remain applicable.

1. **Implement the selected mechanism.** Choose the simplest complete implementation that preserves its intent. Resolve an incompatible detail in the direction with the smallest correction that satisfies the task contract. In debug mode, repair the failing operation and preserve behavior on valid inputs. Record material deviations briefly in the module docstring.
2. **Trace the actual implementation on two inputs.** Pick an admissible ordinary input where the main branch must run and produce a distinguishable result, and a boundary input with a known result after thresholds, clipping, or fallback. Trace both through the output path. For a repair, follow execution beyond the original failure and check that the intended mechanism runs.
3. **Use consistent units and a compatible API.** Check actual intermediate types before converting or subtracting. Convert temporal operands to a common unit explicitly. Measure both fitting and extrapolation on one time axis, accounting for gaps. Check constructor and fit arguments together. If the proposed operation is incompatible, use a supported equivalent and describe the deviation briefly.
4. **Make fallback deliberate and observable.** Restrict fallback to a named condition, such as a missing prerequisite or a recognized fit failure. Keep unsupported arguments and unexpected type errors visible. Use the task's diagnostics channel to explain fallback when available, preserving the output schema.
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
