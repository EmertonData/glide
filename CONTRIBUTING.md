# Contributing to GLIDE

Thank you for considering a contribution to GLIDE! This guide covers everything you need to set up your environment, understand the codebase, and submit a pull request.

Depending on what you want to do, jump to the relevant section:

- **Have a question or an idea you'd like to discuss?** → [GitHub Discussions](https://github.com/EmertonData/glide/discussions)
- **Found a bug?** → [Bug fixes](#1-bug-fixes)
- **Want to add a new estimator or feature?** → [New features](#2-new-features)
- **Fixing docs or adding an example?** → [Documentation](#3-documentation)
- **Improving CI, tooling, or the Makefile?** → [Repository hygiene](#4-repository-hygiene)
- **Restructuring code without changing behaviour?** → [Refactoring](#5-refactoring)
- **New to git, or don't know how to code?** → [A note for non-technical contributors](#a-note-for-non-technical-contributors)

Before writing any code, please [open an issue](https://github.com/EmertonData/glide/issues) to discuss the scope of your change. This is highly recommended and especially important for new estimators and samplers: sharing the reference paper upfront gives maintainers a chance to read it and frame the ticket to guide your implementation. Once the scope is agreed, follow the [Contribution workflow](#contribution-workflow) below to submit your change. The PR template lists all conditions that must be satisfied before requesting a review.

---

## Setup

GLIDE uses [uv](https://docs.astral.sh/uv/) to manage the virtual environment and all dependency groups.

**1. Install uv** (skip if already installed):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Create the virtual environment and install all dependencies:**

```bash
make venv
```

This installs the main package, test dependencies, and documentation dependencies in one step.

**3. Verify the setup by running the test suite:**

```bash
make tests
```

**4. Install the git pre-commit hooks:**

GLIDE uses [prek](https://github.com/rec/prek) (a lightweight pre-commit hook runner) configured in `prek.toml`. The hooks run automatically on every `git commit` and enforce formatting, type checking, and notebook output stripping.

Install the hooks once after cloning:

```bash
uv run prek install
```

**5. Testing notebooks locally (optional):**

The project includes example notebooks in `docs/`. To execute all notebooks locally (on a copy in `build/docs/`, your `docs/` folder is never modified):

```bash
make execute-notebooks
```

Note: Notebooks are also executed in CI for all pull requests, so local execution is optional. The CI workflow ensures notebooks are executed and validated before merge.

**6. Install CodeGraph:**

[CodeGraph](https://github.com/colbymchenry/codegraph) indexes the codebase so that AI coding agents can explore it faster. Install the CLI (tested with version 1.6.2) and build the index of your clone once:

```bash
curl -fsSL https://raw.githubusercontent.com/colbymchenry/codegraph/main/install.sh | sh
codegraph init
```

Restart your agent afterwards. Claude Code is already configured by the repository (it asks you to approve the server on first use). For other agents such as Cursor or Codex, also run `codegraph install` and choose the global location when prompted, so that no configuration is added to your clone. The index lives in `.codegraph/` and is git-ignored, except for `architecture.py`, which draws the package dependency figure from it:

```bash
make architecture
```

This refreshes the index and writes `architecture/packages.png` (and `.svg`). `make architecture-modules` writes `architecture/modules.png`, a denser zoom on the modules of `estimators`, `engines` and `monitors`. Rendering the images requires [Graphviz](https://graphviz.org/download/); without it only the `.dot` source is written.

---

## Contribution workflow

Once an issue is open and its scope agreed, follow these steps to submit your change.

**1. Sync with `main`**

```bash
git checkout main
git pull origin main
make venv
```

**2. Create a branch**

```bash
make branch name=<your-branch-name>
```

This checks out `main`, pulls the latest changes, and creates your branch in one step. Name branches with the same prefixes as commits (see below), e.g. `feat/user-auth`, `fix/bug-fix`, `doc/improve-rendering`.

**3. Make your changes and commit**

Before pushing, run the checks that CI will run:

```bash
make lint
make type-check
make coverage
```

Write commit messages using [Conventional Commits](https://www.conventionalcommits.org/) prefixes: `feat:`, `fix:`, `doc:`, `ref:`, `test:`, `chore:`, `perf:`, `style:`, `build:`, `ci:`.

**4. Open a pull request**

Push your branch and open a pull request against `main`, linking the related issue and adding the relevant labels. Fill in the PR template: it lists all conditions that must be satisfied before requesting a review.

If you use Claude Code, you don't have to do any of this by hand: it has a `create-pr` skill that pushes the branch, fills in the template from your diff, updates the changelog, and applies labels. Just ask it to open the PR for you.

**5. Code review**

Review happens in four stages: self-review, an automated Claude review, a review by a GLIDE maintainer, and a final approval.

- **Self-review.** Read your own diff directly on the GitHub PR page before requesting anyone's review:
  - GitHub highlights changes line by line.
  - The built documentation is visible from the PR.
  - This is the moment to catch typos, dead code, wrongly committed files, naming inconsistencies, or obvious omissions.

  Only request a review once you are satisfied with what you see.
- **Claude review.** If you have access to Claude Code, ask it to review the PR:
  - Install the [GitHub CLI](https://cli.github.com/) and run `gh auth login`.
  - Install the `code-review` plugin with `/plugin`.
  - Run:
    ```
    /code-review
    ```

  Take the feedback seriously: Claude is good at catching bugs, edge cases, and API inconsistencies. You don't have to apply every suggestion, but every ignored piece of feedback should be a conscious decision. Without access to Claude Code, skip this stage: the review and final-approval stages below still cover the same ground by hand.
- **Review.** The GLIDE team reviews the PR for logic, design, and quality. Address every comment: when a reviewer opens a thread, answer it, and only that reviewer closes it once satisfied.
- **Final approval.** Once that review is satisfied, the GLIDE team gives final sign-off before merging.

**6. Squash and merge**

Once approved, the PR is squashed into a single, clean commit on `main`.

### A note for non-technical contributors

You do not need to know how to code to contribute to GLIDE. If you have a notebook, a script, or just an idea for a fix or a new example, open [Claude Code](https://claude.com/product/claude-code) in a clone of this repository and ask it to read this file and open a pull request for you. Claude Code can run every command above (branching, testing, committing, opening the PR) on your behalf, so a working knowledge of Python or git is not a prerequisite. You are still responsible for reviewing what it produces before requesting a review, per the [note on LLM-assisted contributions](#a-note-on-llm-assisted-contributions) below.

---

## Architectural overview

The package is organised around five concerns: **estimators**, **samplers**, **monitors**, **core building blocks**, and **I/O**.

```
glide/
├── estimators/             # Public API — mean estimators
│   ├── ppi.py
│   ├── ...
│
├── monitors/               # Public API — drift monitors over batched data
│   ├── asymptotic_pprm.py
│   ├── ...
│
├── engines/                # Internal — per-unit body optionally shared between an estimator and its monitor
│   ├── ppi.py
│   ├── ...
│
├── samplers/               # Public API — sampling strategies
│   ├── active.py
│   ├── ...
│
├── simulators/               # Public API — synthetic data generators for tests
│   ├── binary.py
│   ├── ...
│
├── confidence_intervals/   # Confidence interval
│   ├── base.py
│   ├── ...
│
├── confidence_sequences/   # Anytime-valid confidence sequences (used by monitors)
│   ├── base.py
│   ├── ...
│
├── mean_inference_results/ # Result types returned by estimators
│   ├── base.py
│   ├── ...
│
├── mean_monitoring_results/ # Result types returned by monitors
│   ├── base.py
│   ├── ...
│
├── core/                   # Centralized parameter validation helpers
│   └── validation.py
│
├── utils.py                # General-purpose helpers
│
└── io/                     # Serialisation helpers (e.g., to_json)
    └── export.py
```

**How the pieces fit together.** Estimators accept raw NumPy arrays and return a `MeanInferenceResult` subclass: prediction-powered estimators return a `PredictionPoweredMeanInferenceResult`, classical ones a `ClassicalMeanInferenceResult`. Every result embeds a `ConfidenceInterval` (e.g. `CLTConfidenceInterval`). Samplers produce the labeled arrays that estimators consume. Monitors follow the same shape for batched, accumulating data: they return a `MeanMonitoringResult` subclass embedding a `ConfidenceSequence` (e.g. `AsymptoticConfidenceSequence`). The `io` module serialises result objects. When a family has both an estimator and a monitor, they can share their per-unit body (validate, transform, tune, then compute mean and std) through a common `Engine` in `glide/engines/`, so the two don't duplicate the same math. Every monitor shares the monitoring logic of the `_AsymptoticRM` base class (`glide/monitors/base.py`); the engine of its family supplies the per-batch validation, tuning, and mean and std computation.

To see how these packages depend on each other, generate the dependency figure with `make architecture` (requires the CodeGraph [setup](#setup)).

---

## Possible contributions

Contributions are listed below.

### 1. Bug fixes

Reproduce the bug in a failing test first — this confirms the bug exists and guarantees it stays fixed. Then make the minimal code change that makes the test pass.

### 2. New features

New estimators and samplers should be backed by a scientific publication. Please first [open an issue](https://github.com/EmertonData/glide/issues) sharing the reference paper to give maintainers a chance to read and frame it to guide your implementation.

**Adding a new estimator — step by step**

1. **Identify** the inputs, outputs, and any tunable hyperparameters.
2. **Implement** the estimator class:
   - Create a properly named file `glide/estimators/<name>.py` for your estimator.
   - `estimate(array1, array2, ...)` runs the method and returns an inference result object. Reuse one from `glide/mean_inference_results` (e.g. a `MeanInferenceResult` subclass) or add a new one there.
   - If your estimator has hyperparameters, these should be optional parameters of `estimate()` with default values.
3. **Export** the new class from `glide/estimators/__init__.py`.
4. **Write unit tests** in `tests/unit/estimators/test_<name>.py`. Cover at minimum:
   - Correct output type and shape.
   - Known outputs for fixed inputs.
   - Doctests in the class docstring.
5. **Write functional tests** in `tests/functional/estimators/test_<name>.py`. If applicable, test expected behaviors and properties of your estimator in specific situations (e.g., the estimator reduces to the classical mean in special cases), see existing files in `tests/functional/estimators` for examples
6. **Write a numpy-style docstring** that includes the reference paper, parameter descriptions, and a small `Examples` section with a minimalistic runnable doctest. See existing estimators for inspiration.
7. **Optionally, add a tutorial notebook** in `docs/tutorials/estimators/<name>.ipynb` demonstrating the estimator on some synthetic data.
8. **Update `CHANGELOG.md`** under the `[Next release]` section.

If this family is likely to get a monitor counterpart too, consider factoring the per-unit computation (validate, transform, tune, then compute mean and std) into a shared `Engine` in `glide/engines/` (see `ppi.py` or `classical.py` for examples), so the estimator and monitor don't duplicate the same math.

**Adding a new sampler — step by step**

1. **Identify** the inputs the sampler requires (e.g. proxy labels, uncertainty scores, stratum labels), the budget parameter, and what values it returns.
2. **Implement** the sampler class:
   - Create `glide/samplers/<name>.py`.
   - `sample(...)` runs the sampling procedure and returns the computed values (at least a vector `xi` of sampling indicators and possibly a vector `pi` of sampling probabilities).
   - If your sampler has hyperparameters, these should be optional parameters of `sample()` with default values.
3. **Export** the new class from `glide/samplers/__init__.py`.
4. **Write unit tests** in `tests/unit/samplers/test_<name>.py`. Cover at minimum:
   - Correct output type and shape.
   - Known analytical results (e.g., uniform inputs should yield equal probabilities).
   - Edge cases for input parameters (e.g. budget equals dataset size).
   - Doctests in the class docstring.
5. **Write functional tests** in `tests/functional/samplers/test_<name>.py`. If applicable, test expected behaviors and properties of your sampler. See existing files in `tests/functional/samplers` for examples.
6. **Write a numpy-style docstring** that includes the reference paper, parameter descriptions, and a small `Examples` section with a minimalistic runnable doctest. See existing samplers for inspiration.
7. **Update `CHANGELOG.md`** under the `[Next release]` section.

**Adding a new monitor — step by step**

1. **Identify** the inputs (e.g. batched labels, the alarm threshold, metric bounds), outputs, and any tunable hyperparameters.
2. **Implement** the monitor class:
   - Create a properly named file `glide/monitors/<name>.py` for your monitor.
   - `detect(y, batches, ...)` runs the method and returns a monitoring result object. Reuse one from `glide/mean_monitoring_results` (e.g. a `MeanMonitoringResult` subclass) or add a new one there.
   - The result embeds a `ConfidenceSequence`: reuse one from `glide/confidence_sequences` (e.g. `AsymptoticConfidenceSequence`) or add a new one there.
   - If your monitor has hyperparameters, these should be optional parameters of `detect()` with default values.
3. **Export** the new class from `glide/monitors/__init__.py`.
4. **Write unit tests** in `tests/unit/monitors/test_<name>.py`. Cover at minimum:
   - Correct output type and shape.
   - Known outputs for fixed inputs.
   - Doctests in the class docstring.
5. **Write functional tests** in `tests/functional/monitors/test_<name>.py`. If applicable, test expected behaviors and properties of your monitor in specific situations (e.g., the monitor's per-batch estimates match the corresponding one-shot estimator), see existing files in `tests/functional/monitors` for examples.
6. **Write a numpy-style docstring** that includes the reference paper, parameter descriptions, and a small `Examples` section with a minimalistic runnable doctest. See existing monitors for inspiration.
7. **Update `CHANGELOG.md`** under the `[Next release]` section.

If an estimator already exists for this family, check whether its per-unit computation lives in a shared `Engine` in `glide/engines/` — reusing it saves you from re-deriving the same math for the monitor, which then reduces to a thin façade over `_AsymptoticRM` (see `asymptotic_pprm.py`).

### 3. Documentation

Corrections, clarifications, and new examples live in `docs/`. Build the docs locally with:

```bash
make doc
```

Both `make doc` and CI's `make doc-build` run with `--strict`, so a warning fails the same way locally as in CI. The only difference is that `make doc` serves `docs/` directly with its own per-notebook cache for fast iteration, while `make doc-build` renders the pre-executed, cache-free copy that CI produces with `make execute-notebooks`.

### 4. Repository hygiene

Improvements to CI, Makefile targets, GitHub Actions workflows, or dependency configuration. These changes should not affect the public API or test behaviour.

### 5. Refactoring

Restructuring code without changing observable behaviour. Refactoring PRs must be accompanied by the full passing test suite and must not be bundled with functional changes.

---

## A note on LLM-assisted contributions

LLM usage is welcome and must be disclosed in the PR description. Reviewers should be aware that LLM-generated code tends to increase review burden: it is often verbose, introduces unnecessary abstractions, and may silently diverge from the project's conventions. Contributors are expected to thoroughly read, understand, and validate every line before submitting — not just run the tests. Undisclosed or unvalidated LLM output is grounds for requesting a rewrite.
