# Working on Scout

`README.md` explains how Scout works, what each file does, and the design decisions. Read it first.

## Test commands

Run these from the project folder, in PowerShell:

```powershell
.venv\Scripts\python.exe -m pytest -q    # the API and the agents
npm --prefix web test                    # the page
npm --prefix web run typecheck           # the page's types
```

One file or one test: `.venv\Scripts\python.exe -m pytest -q tests/test_claims.py -k quote`

Tests must never call the real model. `tests/conftest.py` blocks it.

## Fixing a bug

1. Write a test that shows the bug.
2. Run it before you change the code. It must fail, and for the reason you expect.
3. Fix the code.
4. Run the same test again, unchanged. It must pass. Then run all the tests.
5. Report both results: the failure before and the pass after.

If a test can't show the bug (for example, the model's answers vary), say so. Don't claim the fix is proven.

Example to follow: commit `e05de27` (`git show e05de27`). It is two small fixes, each with its own tests.

## Before you write code

- Look for an existing function first. Settings belong in `app/config.py`.
- A change to search, prompts or the checker can change answers. The tests can't show that. Say that it needs the accuracy test (`python -m evals.run`), which uses the graphics card, so ask first.
- `evals/corpus`, `evals/index`, `evals/results` and `data/docs` hold private documents. This repository is public: never commit them or quote them in tracked files.
