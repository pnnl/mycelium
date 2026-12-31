---
name: run-tests-and-evals
description: Choose, run, write and report tests and LLM evals in this repository. Use when deciding which checks a change needs, running the regression, extended or benchmark tier, setting up model credentials for a run, writing or classifying a test, or reporting results, for example "run the regression tests", "add a test for this". Covers tiers, scopes, credentials, test docstrings and what scripted model replies can and cannot prove.
---

# Run tests and evals

## Choose

Choose one tier and one scope from `pyproject.toml` for each test. Scope is
optional for gate tests. Choose it from the assertion and split a test that
covers two scopes. A release needs `pytest -m "gate or regression"`. Report
extended and benchmark evidence separately.

Browser checks under the applications and the `evals/cycle_sequences` CLI have
separate runners. Read the relevant evaluation README and reviewed case
expectations before running them.

## Credentials

Before an LLM-backed run, source `~/.bash_profile` and then `venv/bin/activate`.
Without `ANTHROPIC_API_KEY` (for `OPAL_LLM_PROVIDER=anthropic`) or
`AWS_BEARER_TOKEN_BEDROCK` (for Bedrock), tests can skip and look like a pass.
Request escalation before any Bedrock-backed command; do not first try it in the
sandbox.

## What a result proves

A claim about model behavior requires the real LLM path. A test with a scripted
reply must state what it does not prove.

## Report results

Report each selection's selected, passed, failed and skipped counts. Scope
results supplement the complete tier result and must not hide failures elsewhere.
A zero-test or all-skipped selection is not evidence that a capability works.
Saved reports apply to their recorded code, inputs and model; historical green
results do not certify the current checkout.

## Write a test

Tests read as setup/skip guard, action, report and final assertion. Make the
assertion easy to find, with diagnostic formatting elsewhere.

Open a test file with this header. Add a fourth note only for unusual operations
such as spawning a server or writing outside the workspace. Do not repeat
markers, skip mechanics or routine run commands.

```python
"""Test contract: the production behavior verified here.

How: the setup and assertion strategy in plain language.
Out of scope: related behavior this file does not cover.
"""
```

A test function's docstring says what it exercises and what makes it pass,
including the meaning of thresholds and parametrized fixtures, so a reader can
decode every constant and expected table without the file header. Keep coverage
claims consistent with assertions.
