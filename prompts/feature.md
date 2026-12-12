---
name: feature
description: Recommend new features, then implement the single best small, verifiable candidate
agent: build
---
## Task

Recommend new features for this project, then implement the single best
candidate that is small, safe, and verifiable. This is an ML lab, not a rewrite.

- Scope: {{default "the whole project" .scope}}
- Mode: {{default "plan" .mode}}

In `plan` mode, make no edits: return the ranked recommendations and the
selected candidate with a proposed plan. In `apply` mode, implement only the
selected candidate and keep the change as small as the feature allows.

## Survey

Before recommending, establish the facts:

1. Read `README.md`, `AGENTS.md`, `pyproject.toml`, and the package layout under
   `src/ticker_ml/`.
2. Read `tests/`, `examples/`, and `.github/workflows/ci.yml`.
3. Read `data/README.md` and `docs/architecture.md` so a proposal respects the
   data seam and the leakage invariants.
4. Identify gaps a user would notice: CLI ergonomics, metrics, feature
   engineering, model variants, error messages, caching, documentation.
5. Do not propose features that need a new external service, a paid API, a GPU,
   or a product decision the maintainer has not made.

## Recommend

Return three to five ranked candidates under `## Recommendations`. For each:

- one sentence of user value;
- the smallest implementation surface;
- the test that proves it;
- the risk, or the reason to defer.

Pick exactly one under `## Selected`:

- implementable without a new runtime dependency (torch/numpy/pandas only);
- bounded: one command, one metric, one model, one data-path improvement;
- has a regression test that fails before the change.

## Implement

In `apply` mode:

- Implement only the selected feature.
- Add or update the narrowest tests. Keep the suite offline and deterministic.
- Do not fit a scaler on validation/test data, shuffle across time, or remove
  the naive baseline.
- Run: `ruff check src/ tests/ examples/ tools/`,
  `ruff format --check src/ tests/ examples/ tools/`,
  `basedpyright src/ticker_ml`, and `python -m pytest -m "not live"`.
- Reference the selected feature in the change summary.

## Constraints

- Do not change behaviour unrelated to the selected feature.
- Do not reformat code you did not touch.
- Do not delete or weaken tests, skip checks, or loosen a linter.
- Do not read or write secrets, credentials, or CI environment files.
- Do not claim an edge from one run; report skill vs naive and the split.
- Stop and report if the feature needs a product decision.

## Output

Return, in this order:

1. `## Recommendations` — ranked candidates with value, surface, test, risk.
2. `## Selected` — the chosen feature and why.
3. `## Changes` — files changed and why, or `none` in `plan` mode.
4. `## Verification` — each command run and its result.
5. `## Follow-ups` — deferred candidates and open questions.
