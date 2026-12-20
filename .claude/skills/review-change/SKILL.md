---
name: review-change
description: Review the current diff of genopt for readability and minimalism before committing. Use after every code change.
---
Read `git diff` and fix, without changing behaviour:

1. **Needed?** Every new function, parameter, attribute, file and dependency has a caller in the library.
   Tests alone don't count.
2. **Simple?** Prefer the shortest clear version: no extra layers, flags or options nobody asked for. Don't repeat
   a validation that already happens elsewhere.
3. **Readable?** Names say what things are. One idea per function. A comment explains *why*, never *what*.
   Docstrings in one or two lines.
4. **Clean?** No dead code, debug prints, commented-out code, unused imports, old names or shims.
5. **Consistent?** Same style as the surrounding code (types, `np.random.Generator`, error messages with the
   wrong value).
6. **Documented?** If users can see the change, `README.md`, `docs/` and the notebooks say the same thing.

Then run the checks in `CLAUDE.md`.
