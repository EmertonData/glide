# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**GLIDE** (Generated Label Inference & Debiasing Engine) is a Python scientific library for rigorous evaluation of GenAI systems using hybrid human/proxy annotations. It implements prediction-powered statistical inference methods (PPI, ASI, Classical) that combine a small set of labeled data with a large set of proxy-labeled data to produce valid, debiased statistical estimates.

- Package name on PyPI: `glide-py`
- Python 3.13+, managed with `uv`

## Development Commands

```bash
make venv          # Create virtual environment (uv sync --all-groups)
make lint          # Ruff linting
make type-check    # Type checking with ty
make tests         # Run all tests (unit + functional)
make unit-tests    # Run unit tests only
make functional-tests # Run functional tests only
make coverage      # Coverage report on unit tests only (100% required; functional tests are excluded)
make pre-commit    # Run pre-commit hooks via prek (not the standard pre-commit CLI)
make execute-notebooks # Execute all Jupyter notebooks (on a copy in build/docs/)
make doc-build     # Render build/docs/ without executing notebooks (run after execute-notebooks)
make doc            # Build and serve documentation locally with MkDocs
make doc-fast       # Same as doc, without executing notebooks
make landing-tests  # Run Node tests for the landing-page PPI widget (requires Node; see .nvmrc)
make check-landing-fixtures # Regenerate docs/landing/tests/fixtures.json from glide-py and fail if it drifted from the committed version
```

Run a single test file: `uv run pytest tests/unit/test_foo.py -vsx`

Do not run `make doc` (or `mkdocs build`) — it executes every tutorial notebook and takes over 10 minutes to complete.

## Architecture

The package has multiple layers:

**`glide/estimators/`** — Public API. Statistical estimators (classical, PPI, ASI, IPW, PTD, and their stratified variants). `ptd_core.py` holds shared internals for families not yet migrated to `glide/engines/`.

**`glide/engines/`** — Internal. Per-unit computation (validate, transform, tune, then compute mean and std) shared between an estimator and its monitor counterpart for the same family. Each family implements the `MeanEstimationEngine` protocol (`base.py`); every family except the PTD one is migrated (classical, PPI, ASI, IPW classical, multi-PPI, and the stratified and clustered variants), with `*_core.py` files holding the internals shared within a structure. Estimator shells call the engine once over the whole dataset; monitor façades loop it once per batch.

**`glide/confidence_intervals/`** — Confidence interval implementations depending on statistical methods.

**`glide/confidence_sequences/`** — Anytime-valid confidence sequences (time-uniform analogue of confidence intervals, multiple successive bounds). `base.py` defines the `ConfidenceSequence` protocol; `asymptotic.py` implements the asymptotic sequence and its computation.

**`glide/samplers/`** — Sampler object implementations (uniform, stratified, cost-optimal, cost-optimal-random, active).

**`glide/monitors/`** — Public API for drift monitoring over batched data (classical, PPI ...). `core.py` holds shared internals.

**`glide/mean_inference_results/`** — Result dataclasses returned by estimators. `base.py` defines `MeanInferenceResult`; `classical.py` and `prediction_powered.py` extend it.

**`glide/mean_monitoring_results/`** — Result dataclasses returned by monitors. `base.py` defines `MeanMonitoringResult`, wrapping a `ConfidenceSequence`; `classical.py` and `prediction_powered.py` extend it.

**`glide/core/`** — Centralized parameter validation helpers (`validation.py`). Import from here rather than duplicating checks across modules.

**`glide/scientific_validation.py`** — `run_monte_carlo()` utility used by deep-dive validation notebooks.

**`glide/simulators/`** — Synthetic dataset generators and annotation simulators for testing and validation.

**`glide/io/`** — Serialisation helpers.

<!-- CODEGRAPH_START -->
## CodeGraph

In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.

If there is no `.codegraph/` directory, skip CodeGraph entirely — indexing is the user's decision.
<!-- CODEGRAPH_END -->

## Testing Requirements

- Tests live in `tests/unit/` and `tests/functional/`
- Both directories mirror the `glide/` folder structure exactly (e.g., `glide/estimators/foo.py` → `tests/unit/estimators/test_foo.py`); `tests/functional/` contains tests verifying statistical properties of estimators, samplers and simulators
- pytest runs with `--import-mode=importlib --doctest-modules`, so module docstrings are also tested
- Every new feature needs: doctests in the docstring + unit tests + analytical verification where relevant (assert against hardcoded expected values, not values computed inline by the test itself — e.g., `CLTConfidenceInterval(mean=0, std=1, confidence_level=0.95)` → bounds `±1.96`, or StratifiedPPI with one stratum must equal PPI)
- 100% coverage is enforced
- Test names: `test_<name_of_tested_function>` with optional descriptive suffixes (e.g., `test_generate_binary_dataset_invalid_correlation`)
- Each distinct scenario (input combination, edge case, or error condition) gets its own test function — do not write two test functions that exercise the exact same code path with equivalent inputs
- Use the smallest arrays possibles (typically 2 elements, rarely more than 10); tests must be lightning fast
- Use fixtures to factorize pervasive test elements (shared arrays, estimator instances, etc.)
- Existing test files are the canonical reference for structure and patterns — follow `tests/unit/estimators/test_ppi.py`, `tests/unit/simulators/test_binary.py`, etc. when writing new test files
- Use `pytest.approx(value, abs=<tol>)` when comparing scalar floats in tests — tolerance should be as small as possible given the precision of the expected value
- Use `np.testing.assert_allclose` when comparing arrays of floats in tests
- Use `np.testing.assert_array_equal` when comparing arrays of strings or categories in tests
- Prefer asserting exact expected values over aggregate checks alone — if the expected array contents can be derived from the test inputs, assert them with `np.testing.assert_array_equal` or `np.testing.assert_allclose` rather than checking aggregates like `len()` or `.shape`. BAD: `assert len(result) == 2`; GOOD: `np.testing.assert_array_equal(result, np.array([5.0, 6.0]))`
- No comments within unit test functions. Encode non-obvious derivations as named variables in the test body instead
- Never write a test that doesn't actually test anything — e.g., asserting on a copy made after the function call, or asserting a value that is always true regardless of the implementation
- To assert a mock called once with scalar/list arguments, use `assert_called_once_with(...)`.
- To assert a mock called once with numpy array arguments, use `assert_called_once()` followed by `np.testing.assert_array_equal(mock.call_args[0][i], ...)` for each array argument.
- To assert a mock called multiple times with scalar arguments, use `assert_has_calls([call(...), call(...)])` to verify each call in order.
- To assert a mock called multiple times with numpy arguments, verify each call individually via `call_args_list`.
- Never use `assert_called_with`, `assert_any_call`, or `assert mock.call_count == N` alone.
- Name every mock variable `mock_<mocked_function_name>`, stripping the leading underscore from private functions — BAD: `mock`, `mock_nan`, `mock_bounds`; GOOD: `mock_validate_has_no_nan`, `mock_validate_bounds`.
- All delegation checks for a given function belong in a single `test_<function>_delegates_to_validation` test. Before adding a new delegation assertion, check whether that test already exists and extend it rather than creating a new one.
- Engine and estimator tests never re-test validation errors raised by shared helpers in `glide/core/validation.py` (no `pytest.raises` on unequal lengths, too few labeled values, out-of-range probabilities, etc.): the error messages are tested once in `tests/unit/core/test_validation.py` and the `test_<function>_delegates_to_validation` test proves the helper is called. Only add a `pytest.raises` test for an error raised by logic specific to that engine or estimator (see `test_fit_tuning_parameter_wraps_error_with_stratum_identifier` in `tests/unit/engines/test_stratified_ppi.py`)
- Monitor tests follow `tests/unit/monitors/test_asymptotic_pprm.py`; their functional tests check that per-batch estimates match the corresponding estimator on that batch alone
- Engine `_preprocess` gets one `test_preprocess_valid_output` on a single hardcoded example, not one test per row-filtering edge case: put the edge-case rows (e.g. a zero-probability row, a NaN label) into that example's fixtures instead. The canonical engine test layout is `delegates_to_validation`, `valid_output`, `fit_tuning_parameter`, `compute_mean_and_std` (see `tests/unit/engines/test_ppi.py`, `tests/unit/engines/test_clustered_classical.py`)

## Code Conventions

- Line length: 120
- Use `np.hstack` or `np.vstack` instead of `np.concatenate` whenever possible
- Use NumPy vectorization instead of Python for loops whenever possible

### Naming

- **Self-explanatory, no abbreviations** — BAD: `ess`, GOOD: `effective_sample_size`
- **Consistent across classes** — all estimators must use the same name for equivalent concepts (e.g., don't use `ppi_mean` in one and `asi_mean` in another; use `compute_mean_estimate` everywhere)
- **UPPER_CASE for global constants and parameters, lower_case for computed values** — a variable holding a user-supplied budget is `BUDGET`; a variable holding a computed result is `cost`
- **Leading underscore for private or internal helpers** — e.g., `_preprocess`, `_compute_weights`
- **Avoid confusable names** — e.g., `pi_value` reads as `p-value`; choose an unambiguous alternative

### Return Statements

Do not assign a value to a variable solely to return it on the next line; return it directly. Only assign a named variable first when it is used more than once, or when the name itself adds clarity a reader would otherwise lack.

```python
# BAD
result = a * b + c
return result

# GOOD
return a * b + c
```

### Type Annotations

Use built-in generics for collections (PEP 585). Use PEP 604 `X | Y` unions instead of `Union`. Write optional values as `X | None` instead of `Optional[X]`:

- BAD: `List[str]`, `Dict[str, int]`, `Tuple[int, ...]`, `Union[float, NDArray]`, `Optional[int]`
- GOOD: `list[str]`, `dict[str, int]`, `tuple[int, ...]`, `float | NDArray`, `int | None`

Import abstract types (`Sequence`, `Hashable`, `Callable`, ...) from `collections.abc`, not from `typing`. Import the remaining generics (e.g. `Generic`) from `typing`.

Never use `object` or `Any` as type annotations, use precise types or protocols instead.

### Boolean Parameters

Any function or method parameter typed `bool` (or with a boolean default) must be keyword-only (placed after a bare `*` in the signature). This applies to public and private functions alike, including internal helpers only called positionally from within the same module.

```python
# BAD
def estimate(self, y_true: NDArray, y_proxy: NDArray, power_tuning: bool = True) -> ...: ...


# GOOD
def estimate(self, y_true: NDArray, y_proxy: NDArray, *, power_tuning: bool = True) -> ...: ...
```

### Zip Strictness

Every `zip()` call must pass an explicit `strict=` argument. Use `strict=True` whenever the iterables are expected to have the same length, so a mismatch raises instead of silently truncating; use `strict=False` only when truncation is intended. This applies to library code, tests and notebook code cells alike.

```python
# BAD
for estimate, label in zip(estimates, labels):
    ...


# GOOD
for estimate, label in zip(estimates, labels, strict=True):
    ...
```

### Type Conversions

Do not use needless type conversions like `float()` or `int()` unless required by the caller or for debugging purposes.

### Error Handling

- Raise `TypeError` for a parameter of the wrong type (e.g. not an integer).
- Raise `ValueError` for a parameter of the right type but an invalid value (out-of-range, shape mismatch, NaN where not allowed).
- Raise `RuntimeError` for invalid state — e.g., calling a method before a required prerequisite (like `fit()` before `sample()`).
- Never define custom exception classes.
- Always include the bad value in the message: `f"'param' must be > 0; got {value!r}."` Terminate messages with a period.
- Only validate at public API boundaries. Centralizing checks into a private `_preprocess` helper is fine; re-checking the same condition in downstream private helpers is not.
- Always pass an explicit `stacklevel` to `warnings.warn`. Use the number of frames between the `warn` call and user code (e.g. `stacklevel=3` for a private helper called by a public method), so the warning points at the user's line rather than at library internals.

### Comments

Only add a comment when the *why* is non-obvious: a hidden constraint, a subtle invariant, a workaround for a specific bug, behavior that would surprise a reader. No comments restating what the code does.

### Ambiguous Unicode Characters

Strings, comments and docstrings (including notebook code cells) must not contain Unicode characters that look like an ASCII one. Characters that are not ambiguous (e.g. `θ`, `Σ`, `²`, `·`) are allowed. Replace the ambiguous ones, there is no autofix:

- Spell out the Greek letter: `rho` instead of `ρ`
- Use a shape tuple or `x` instead of `×`: `(2, n_samples)` instead of `2 × n_samples`
- Use `-` instead of an en dash in compound words and labels (`proxy-true correlation`), and "to" in numeric ranges (`0 to 3`)

### Docstrings

- NumPy-style docstrings for all public API; paper references go exclusively in the `References` section. Never mention papers inline in parameter descriptions, summaries, or notes
- Public API docstrings must include an `Examples` section with runnable doctests
- In doctests, always import from the public package namespaces: `from glide.estimators import ...`, `from glide.samplers import ...`, `from glide.simulators import ...` — never from submodules directly.
- Every public method, including public magic methods such as `__call__` or `__len__`, must have a docstring.
- **No docstrings for unit test functions or private methods** — test code is self-documenting via clear variable names and assertion structure; private methods are internal only.
- **Functional test functions may carry a one-line docstring** stating the statistical property being verified, since it is often not obvious from the test name alone (e.g. prefix consistency, mirror symmetry). Keep it to a single sentence.

### Documentation

- MkDocs with mkdocstrings; docs must build without warnings
- Register every new tutorial in the `mkdocs.yml` navigation and in `docs/tutorials/index.md` (for a monitor, its row in the Phase 4 table).
- Always specify image widths as a percentage (e.g. `width="80%"`), never as fixed pixels.
- Update `CHANGELOG.md` for any user-facing changes (Keep a Changelog format, SemVer)
- Always add elements to the "Added" or "Changed" sections of `CHANGELOG.md` at the top of the existing list
- Keep the `CHANGELOG.md` user-friendly and concise
- Keep the requirements list in `docs/getting-started/installation.md` identical to `requires-python` and the `dependencies` of `pyproject.toml`: same packages, same lower bounds. Whenever a bound changes (manually or through dependabot), update both in the same PR, together with the Python classifiers and `.python-version` when the minimum Python changes. Every lower bound must be no older than the minimum given by the [SPEC 0](https://scientific-python.org/specs/spec-0000/) drop schedule for the quarter of the next release (the next release in a quarter drops the versions scheduled for that quarter; 2 years for core packages, 3 years for Python), and never below what the minimum supported `scipy` itself requires of that package (read its `requires_dist` on PyPI). After changing a bound, check that the unit tests pass in an environment pinned to the lowest versions.
- Whenever a new public estimator, sampler, or monitor class is added, update the "Implemented Algorithms" table in `README.md` in the same PR, but only for classes implementing a published method, e.g. PPI (`estimators.PPIMeanEstimator`) or PPRM (`monitors.AsymptoticPPRM`) get an entry, a classical baseline (e.g. `estimators.ClassicalMeanEstimator`) does not. Add a row to the table and append any newly cited papers to the numbered References list, reusing existing reference numbers if applicable. A row's reference numbers should correspond to the papers cited in that class's own docstring.
- Avoid using and escaping underscores in math mode in jupyter notebooks.
- Avoid making excessive use of dashes like this — when writing documentation and notebooks. Prefer commas, colons and parentheses where possible.
- In documentation and tutorials, always spell out "confidence interval" instead of using "CI", which is easily confused with "continuous integration".

#### Tutorials vs. user guides vs. deep dives

These three document types have distinct purposes and must not bleed into each other.

- **Tutorials** show how to use the public API. They must not expose private attributes or methods, must not be math-heavy (that belongs in the user guide), and must tell a coherent end-to-end story. If a tutorial section feels like it is documenting the implementation rather than teaching usage, move it or cut it. Tutorials must also stay lean: no Monte Carlo loops, no coverage sweeps, no helper machinery for validation-style analyses (those belong in deep dives, which the tutorial links to at the end). Mirror the closest sibling tutorial section by section: same summary table, at most 3 key takeaways (each adding something the others do not), and the same closing "Want to go further?" line linking to the scientific validation notebook.
- **Deep dives / validation notebooks** are for scientific validation. They test the statistical validity of one or more workflows, where each workflow covers a full pipeline: data generation, annotation, then estimation. Results are stochastic and depend on a random seed. Monte Carlo simulations must use a single external loop over seeds, calling each workflow once per iteration. Note that workflows do not fully isolate from each other: data generation is typically shared across them. Figures must appear at the right point in the narrative.
- **User guides** document the mathematical foundations of each implemented method (sampling or estimation). For each method, lay out the mathematical setting: expected inputs, computed quantities, and their main properties, taking inspiration from pre-existing sections in the guide. When a reference paper exists, formulas must be consistent with it; notation may diverge from the paper when needed to preserve consistency across the guide as a whole. Never reference the implementation directly: no pseudocode, no mentions of class or method names.

#### Tutorial baselines

A comparison is only informative if each baseline differs from the featured method by exactly one ingredient. A baseline that differs on two confounds the conclusion. To illustrate two ingredients, use two baselines, one per ingredient, as the monitoring tutorials do: the per-batch naive baseline removes anytime validity while keeping the proxy labels, and the classical monitor removes the proxy labels while keeping anytime validity.

- Before writing a tutorial, list the ingredients of the featured method (proxy labels, data structure such as strata, clusters or several proxies, sampling design, anytime validity). Each baseline in the comparison table must remove exactly one of them and keep all the others.
- A takeaway may only attribute a gain to the ingredient the comparison isolates. Do not credit the proxy labels or the structure for a speed-up that the chosen baselines cannot separate.
- If the matching baseline does not exist in the library, stop. Do not write the tutorial against a substitute. Report the missing estimator or monitor to the user, so a ticket can be opened and the tutorial put on hold.

#### Scientific consistency in notebooks

Figures, printed values, and inline text must be mutually consistent — if the text says one number and the figure or table shows another, all occurrences must be corrected together. Sampling rules and notation must match the paper (e.g., πᵢ ∈ (0,1), not [0,1], in theory sections). Statistical framing must be precise: never say "removes bias" without specifying which bias. Avoid stating explicit variable or experimental numerical values (rates, delays, batch counts, percentages) directly in prose; describe results qualitatively instead (e.g., "detects faster", "stays within budget") and let the figures, tables, and printed cell outputs carry the precise numbers, so nothing in the text needs to be hand-updated when the notebook is re-run or its parameters change.

### Code Hygiene

Remove debug cells, dead code, and stray blank lines before merging. This applies to Python files and Jupyter notebooks alike.

### No Redundancy

Information should appear exactly once. If two classes share logic (e.g., a validation raise), extract it rather than duplicating. If two doc sections say the same thing, remove one.

### Authorship Metadata

The software author lists (`authors` in `pyproject.toml` and the top-level `authors` in `CITATION.cff`) must always contain the same people in the same order; change them together in the same PR. The `preferred-citation` block of `CITATION.cff` cites a different work and keeps its own author list and venue. `maintainers` in `pyproject.toml` is a separate list. Before adding or removing a name, grep the repository for other author lists (documentation, `README.md`, newsletter sources) and align them.

### Commit Messages

Use Conventional Commits prefixes:

- `feat:` — new feature
- `fix:` — bug fix
- `doc:` — documentation only
- `ref:` — code restructuring, no behaviour change
- `test:` — adding or fixing tests
- `chore:` — maintenance tasks (config, tooling, dependencies, CI)
- `perf:` — performance improvement
- `style:` — formatting, no logic change
- `build:` — build system or dependency changes
- `ci:` — CI/CD pipeline changes

### Consistency and Propagation

Before adding a new class, function, or module, find the nearest equivalent already in the codebase and verify that the new code mirrors it in structure, naming, and block ordering. When a good pattern appears in new code that the existing code lacks, propagate it to the existing code in the same PR. When a rename or refactor touches one site, grep for all other sites that use the old name and update them before considering the work done. When adding an estimator or monitor for a new data structure or information source (strata, clusters, several proxies, active sampling), check that its label-only counterpart for the same structure exists. If it does not, it is part of the same deliverable, or a blocking dependency listed in the ticket.
