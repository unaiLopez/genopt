---
name: review-change
description: Review the current diff of genopt for readability and minimalism before committing. Use after every code change.
---
Read `git diff` and fix, without changing behaviour:

1. **Needed?** Every new function, parameter, attribute, file and dependency has a caller in the library.
   Tests alone don't count.
2. **Simple?** No extra layers, flags or options nobody asked for. Don't repeat
   a validation that already happens elsewhere.
3. **Readable?** This wins over brevity. Read every new line once: if you have to stop to parse it, split it.
   - One idea per line, up to 120 characters. Name the intermediate values: `is_inside = ...`, then `points[is_inside]`.
   - One assignment per line. `a, b = pair` unpacks one value and is fine; `a, b = f(x), g(y)` is not.
   - No nested comprehensions or conditional expressions. Use a loop, an `if` or a helper function.
   - Names say what things are. One idea per function. A comment explains *why*, never *what*.
     Docstrings in one or two lines.
4. **Clean?** No dead code, debug prints, commented-out code, unused imports, old names or shims.
5. **Consistent?** Same style as the surrounding code (types, `np.random.Generator`, error messages with the
   wrong value).
6. **Documented?** If users can see the change, `README.md`, `docs/` and the notebooks say the same thing. Search for the old
   numbers and names: `grep -rn "<old>" README.md docs examples --include=*.md --include=*.ipynb`.
7. **Bounded and reproducible?** Memory doesn't grow with the run, a generation never exceeds its evaluations, and the seed
   rule of `CLAUDE.md` holds.
8. **Robust?** Numeric code survives NaN, infinite, huge and tiny scores, flat functions and optima on the bounds.

Then run the checks in `CLAUDE.md`.
