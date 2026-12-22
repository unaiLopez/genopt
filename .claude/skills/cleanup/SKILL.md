---
name: cleanup
description: Periodic sweep of the whole genopt codebase and its docs for dead, deprecated or redundant content. Use every few features, or when asked to clean up.
---
1. List candidates:
   - `pip install vulture && vulture genopt scripts --min-confidence 60`
   - `grep -rniE "deprecat|legacy|compat|old |todo|noqa|pragma" genopt tests scripts`
   - Methods and parameters used only by tests; constants nobody reads; validations repeated in two places.
   - Files nobody runs (helper scripts, conftest hacks); CI flags equal to their defaults.
   - Duplicated helpers. Merge them only if the cost doesn't change.
   - Stale comments in `.github/`, `mkdocs.yml` and `scripts/`: compare them with the command next to them.
   - `scripts/profile_speed.py` with a large `other`: a new stage is missing from `STAGES`.
   - Docs: files missing from `nav` in `mkdocs.yml`, images nobody links (`grep -rF <name>`), internal plans, and the same
     table or explanation on two pages. Keep one and link to it.
   - Docs that are missing: public arguments, scripts and behaviours that no page mentions.
2. **Write a plan and ask before deleting**, unless the user already named what to delete. Mark what breaks the public API.
3. Delete. Update the tests that used the removed code, testing through the public API instead.
4. Behaviour must stay identical: the full benchmark gives +0.00 on every problem and the notebooks' outputs don't
   change. Then the checks in `CLAUDE.md`.
5. Remove every mention of the deleted things from `README.md`, `docs/` and `.claude/skills/`, and fix the links to moved
   sections.
