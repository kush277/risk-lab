# CLAUDE.md

Rules for working in this repository.

1. **Synthetic or public data only.** Never use, request, or commit private,
   proprietary, or personal data. Generate synthetic data in code, or use
   clearly public datasets and name the source. Anything sensitive stays out of
   the repo (`data/private/` and `.env` are git-ignored for that reason).
2. **Explain each step in plain words.** Before or alongside each change or
   calculation, say what it does and why, without jargon where plain language
   will do.
3. **Recompute numbers before saying they're done.** Any figure reported as a
   result must be re-run from the code and checked, not copied from memory or
   an earlier run.
4. **One README per module.** Each module (R0–R6) lives in its own folder with
   its own `README.md` describing its purpose, inputs, outputs, and how to run it.
